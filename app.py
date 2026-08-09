import streamlit as st
from vectorstore import VectorStore
from chatbot import Chatbot


def main():
    st.set_page_config(page_title="Document QA Bot", page_icon="🤖")
    st.title("Document QA Bot 🤖")
    st.write("Upload a PDF, enter your API keys, and ask questions about the document!")

    # Chat history persists across reruns for the current session
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    # Cache the built vector store so re-asking questions doesn't re-index the PDF
    if "vectorstore" not in st.session_state:
        st.session_state["vectorstore"] = None
    if "indexed_file" not in st.session_state:
        st.session_state["indexed_file"] = None

    with st.sidebar:
        st.header("API Keys 🔑")
        cohere_api_key = st.text_input("Cohere API Key", type="password")
        pinecone_api_key = st.text_input("Pinecone API Key", type="password")
        st.caption(
            "Get a free Cohere trial key at dashboard.cohere.com and a free "
            "Pinecone key at app.pinecone.io — neither key is stored anywhere."
        )

    uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
    user_query = st.text_input("Ask a question based on the document")
    submitted = st.button("Submit")

    if submitted:
        if not uploaded_file or not cohere_api_key or not pinecone_api_key:
            st.warning("Please upload a PDF and enter both API keys before submitting.")
        elif not user_query.strip():
            st.warning("Please enter a question.")
        else:
            # Only rebuild the index if a new file was uploaded
            if st.session_state["indexed_file"] != uploaded_file.name:
                with st.spinner("Reading and indexing the PDF..."):
                    with open("uploaded_document.pdf", "wb") as f:
                        f.write(uploaded_file.read())
                    st.session_state["vectorstore"] = VectorStore(
                        "uploaded_document.pdf", cohere_api_key, pinecone_api_key
                    )
                    st.session_state["indexed_file"] = uploaded_file.name

            with st.spinner("Generating response..."):
                chatbot = Chatbot(st.session_state["vectorstore"], cohere_api_key)
                response, retrieved_docs = chatbot.respond(user_query)

                # Consume the stream once here and store the plain text,
                # since a generator can only be iterated a single time.
                accumulated_response = ""
                for event in response:
                    if event.event_type == "text-generation":
                        accumulated_response += event.text

                st.session_state["chat_history"].append(
                    (user_query, accumulated_response, retrieved_docs)
                )

    # Display chat history, most recent first
    if st.session_state["chat_history"]:
        st.divider()
        for user_query, answer, retrieved_docs in reversed(st.session_state["chat_history"]):
            st.markdown(f"**You:** {user_query}")
            st.markdown(f"**Bot:** {answer}")
            if retrieved_docs:
                with st.expander("Sources used for this answer"):
                    for i, doc in enumerate(retrieved_docs, start=1):
                        st.markdown(f"**Chunk {i}:** {doc.get('text', '')}")
            st.markdown("---")


if __name__ == "__main__":
    main()
