import uuid
import cohere


class Chatbot:
    """
    Handles the 'generation' half of the RAG pipeline: decides whether the
    question needs document search, retrieves supporting chunks from the
    VectorStore when it does, and streams a grounded answer back.
    """

    def __init__(self, vectorstore, cohere_api_key: str):
        self.vectorstore = vectorstore
        self.conversation_id = str(uuid.uuid4())
        self.co = cohere.Client(cohere_api_key)

    def respond(self, user_message: str):
        # Ask the model whether this question needs a document search,
        # and if so, what to search for.
        search_check = self.co.chat(
            message=user_message,
            model="command-r",
            search_queries_only=True,
        )

        retrieved_docs = []
        if search_check.search_queries:
            for query in search_check.search_queries:
                retrieved_docs.extend(self.vectorstore.retrieve(query.text))

            response = self.co.chat_stream(
                message=user_message,
                model="command-r",
                documents=retrieved_docs,
                conversation_id=self.conversation_id,
            )
        else:
            response = self.co.chat_stream(
                message=user_message,
                model="command-r",
                conversation_id=self.conversation_id,
            )

        return response, retrieved_docs
