import time
import cohere
import fitz  # PyMuPDF
from pinecone import Pinecone, ServerlessSpec


class VectorStore:
    """
    Handles the 'retrieval' half of the RAG pipeline:
      1. Extract text from a PDF
      2. Split the text into overlapping-free chunks
      3. Embed each chunk with Cohere's embedding model
      4. Store the embeddings in a Pinecone vector index
      5. Retrieve + rerank the most relevant chunks for a given query
    """

    def __init__(self, pdf_path: str, cohere_api_key: str, pinecone_api_key: str,
                 index_name: str = "rag-qa-bot"):
        self.pdf_path = pdf_path
        self.co = cohere.Client(cohere_api_key)
        self.pinecone_api_key = pinecone_api_key
        self.index_name = index_name

        self.chunks = []
        self.embeddings = []

        self.retrieve_top_k = 10
        self.rerank_top_k = 3

        self.load_pdf()
        self.split_text()
        self.embed_chunks()
        self.index_chunks()

    # ---------- 1. Load ----------
    def load_pdf(self):
        self.pdf_text = self.extract_text_from_pdf(self.pdf_path)

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        text = ""
        with fitz.open(pdf_path) as pdf:
            for page_num in range(pdf.page_count):
                page = pdf.load_page(page_num)
                text += page.get_text("text")
        return text

    # ---------- 2. Split ----------
    def split_text(self, chunk_size: int = 1000):
        """Greedy sentence-packing chunker: keeps whole sentences together
        and starts a new chunk once the size budget is exceeded."""
        sentences = self.pdf_text.split(". ")
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += sentence + ". "
            else:
                if current_chunk.strip():
                    self.chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        if current_chunk.strip():
            self.chunks.append(current_chunk.strip())

        if not self.chunks:
            raise ValueError("No text could be extracted from the PDF.")

    # ---------- 3. Embed ----------
    def embed_chunks(self, batch_size: int = 90):
        total_chunks = len(self.chunks)
        for i in range(0, total_chunks, batch_size):
            batch = self.chunks[i:min(i + batch_size, total_chunks)]
            batch_embeddings = self.co.embed(
                texts=batch, input_type="search_document", model="embed-english-v3.0"
            ).embeddings
            self.embeddings.extend(batch_embeddings)

    # ---------- 4. Index ----------
    def index_chunks(self):
        pc = Pinecone(api_key=self.pinecone_api_key)

        if self.index_name not in pc.list_indexes().names():
            pc.create_index(
                name=self.index_name,
                dimension=len(self.embeddings[0]),
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            # wait until the freshly created index is ready before upserting
            while not pc.describe_index(self.index_name).status["ready"]:
                time.sleep(1)

        self.index = pc.Index(self.index_name)

        chunks_metadata = [{"text": chunk} for chunk in self.chunks]
        ids = [str(i) for i in range(len(self.chunks))]
        vectors = list(zip(ids, self.embeddings, chunks_metadata))

        # upsert in batches to stay under Pinecone's request size limits
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            self.index.upsert(vectors=vectors[i:i + batch_size])

    # ---------- 5. Retrieve ----------
    def retrieve(self, query: str) -> list:
        query_emb = self.co.embed(
            texts=[query], model="embed-english-v3.0", input_type="search_query"
        ).embeddings[0]

        res = self.index.query(vector=query_emb, top_k=self.retrieve_top_k, include_metadata=True)
        matches = res.get("matches", [])
        if not matches:
            return []

        docs_to_rerank = [match["metadata"]["text"] for match in matches]
        rerank_results = self.co.rerank(
            query=query,
            documents=docs_to_rerank,
            top_n=min(self.rerank_top_k, len(docs_to_rerank)),
            model="rerank-english-v3.0",
        )
        return [matches[result.index]["metadata"] for result in rerank_results.results]
