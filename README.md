# RAG-Based Document Question Answering System 🤖📄

A **Retrieval-Augmented Generation (RAG)** pipeline that lets you upload a PDF, ask questions about its contents, and get answers grounded in that document. It combines **Cohere** (embeddings, reranking, and the LLM), **Pinecone** (vector storage/search), and **Streamlit** (the UI).

---

## How it works

RAG has two halves:

1. **Retrieval** (`src/vectorstore.py`)
   - Extract text from the uploaded PDF (PyMuPDF)
   - Split it into ~1000-character chunks, keeping sentences intact
   - Embed each chunk with Cohere's `embed-english-v3.0` model
   - Store the embeddings in a Pinecone vector index
   - At query time: embed the question, fetch the top-10 nearest chunks, then use Cohere's reranker to narrow that down to the 3 most relevant

2. **Generation** (`src/chatbot.py`)
   - Ask the model whether the question needs a document lookup at all (skips retrieval for small talk)
   - If it does, pass the retrieved chunks to the LLM as grounding `documents`
   - Stream the answer back token by token

`src/app.py` wires both halves together behind a simple Streamlit interface.

---

## Features ✨
- **PDF processing** — extracts and chunks text from any uploaded PDF
- **Semantic retrieval** — Cohere embeddings + Pinecone similarity search, refined with a reranker
- **Grounded answers** — the LLM only answers from the retrieved chunks, and you can expand "Sources used for this answer" to see exactly which chunks were used
- **Chat history** — questions and answers persist for the session

---

## How to Use 🚀

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get API keys
- **Cohere**: sign up at [dashboard.cohere.com](https://dashboard.cohere.com) for a free trial key
- **Pinecone**: sign up at [app.pinecone.io](https://app.pinecone.io) for a free key

Both keys are entered directly in the app's sidebar at runtime — they are never written to disk or hardcoded.

### 3. Run the app
```bash
cd src
streamlit run app.py
```

### 4. Use it
Open the URL Streamlit prints (typically `http://localhost:8501`), upload a PDF, enter your API keys in the sidebar, type a question, and hit **Submit**.

> Running inside the included dev container / Codespace does this automatically — it installs dependencies and starts Streamlit on port 8501 for you.

---

## Project Structure 📁
```
├── .devcontainer/devcontainer.json  # Codespaces / dev container config
├── src/
│   ├── app.py            # Streamlit interface
│   ├── vectorstore.py    # PDF loading, chunking, embedding, indexing, retrieval
│   └── chatbot.py        # Retrieval-aware chat logic
├── requirements.txt      # Project dependencies
└── README.md             # This file
```

---

## Notes / Limitations
- Each new PDF upload creates/reuses a Pinecone index named `rag-qa-bot`; re-uploading the same filename reuses the existing in-session vector store instead of re-indexing.
- Chunking is a simple greedy sentence-packer (~1000 characters per chunk) — fine for typical text PDFs, but scanned/image-only PDFs won't extract any text.
- This is intentionally a minimal reference implementation of the RAG pattern, not a production system (no auth, no persistence across restarts beyond Pinecone itself, single document at a time).

---

## Future Enhancements 🚧
- Multi-document support
- Export chat history
- Support for scanned PDFs via OCR
- Swap in a local/open-source embedding + LLM stack as an alternative to Cohere

## License 📜
Licensed under the Apache License 2.0 — see `LICENSE`.
