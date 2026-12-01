
import streamlit as st

from langchain_core.chat_history import InMemoryChatMessageHistory

from src.document_loader import (
    load_uploaded_documents,
    load_multiple_websites
)

from src.text_splitter import split_documents
from src.retriever import get_retriever
from src.llm import get_llm
from src.rag_chain import create_rag_chain


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG AI Chatbot")
st.caption("Ask questions from your documents and websites.")


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()

if "source_names" not in st.session_state:
    st.session_state.source_names = []


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("⚙️ Settings")

    # Document upload
    st.subheader("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.caption("Selected files:")

        for file in uploaded_files:
            st.write("📄", file.name)

    st.divider()

    # Website URLs
    st.subheader("🌐 Website URLs")

    urls_input = st.text_area(
        "Enter URLs (one per line)",
        placeholder="https://www.python.org\nhttps://example.com"
    )

    urls = [
        url.strip()
        for url in urls_input.splitlines()
        if url.strip()
    ]

    if urls:
        st.caption("Entered websites:")

        for url in urls:
            st.write("🔗", url)

    st.divider()

    # LLM settings
    st.subheader("🧠 Model Settings")

    provider = st.selectbox(
        "Select Provider",
        ["Ollama", "Groq"]
    )

    # Model selection
    if provider == "Ollama":

        model_name = st.selectbox(
            "Select Model",
            [
                "gemma3:1b",
                "llama3.2:3b",
                "mistral:7b"
            ]
        )

    else:

        model_name = st.selectbox(
            "Select Model",
            [
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-20b"
            ]
        )

    # Temperature
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1
    )

    st.caption(
        "Lower = focused answers. Higher = creative answers."
    )

    st.divider()

    # ---------------- PROCESS DOCUMENTS ----------------

    if st.button(
        "📥 Process Documents",
        use_container_width=True
    ):

        documents = []

        try:

            with st.spinner("Processing documents..."):

                # Load uploaded files
                if uploaded_files:

                    file_docs = load_uploaded_documents(
                        uploaded_files
                    )

                    documents.extend(file_docs)

                # Load websites
                if urls:

                    web_docs = load_multiple_websites(urls)

                    documents.extend(web_docs)

                if not documents:

                    st.warning(
                        "Please upload files or enter website URLs."
                    )

                else:

                    # Split documents
                    chunks = split_documents(documents)

                    # Create retriever
                    retriever = get_retriever(chunks)

                    # Save retriever
                    st.session_state.retriever = retriever

                    # Save source names
                    file_names = [
                        file.name for file in uploaded_files
                    ] if uploaded_files else []

                    st.session_state.source_names = (
                        file_names + urls
                    )

                    # Reset old conversation
                    st.session_state.messages = []

                    st.session_state.chat_history.clear()

                    st.success(
                        f"Successfully processed {len(documents)} documents/pages!"
                    )

        except Exception as e:

            st.error(f"Processing error: {e}")

    # ---------------- PROCESSED SOURCES ----------------

    if st.session_state.source_names:

        st.divider()

        st.subheader("📚 Processed Sources")

        for name in st.session_state.source_names:
            st.caption("📄 " + name)

    st.divider()

    # ---------------- CLEAR CHAT ----------------

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.chat_history.clear()

        st.rerun()


# ---------------- MAIN CHAT AREA ----------------

if st.session_state.retriever is None:

    st.info(
        "👈 Upload your documents or enter website URLs "
        "and click Process Documents to start."
    )

else:

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User question
    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):

            try:

                with st.spinner("Thinking..."):

                    # Initialize selected LLM
                    llm = get_llm(
                        provider=provider,
                        model_name=model_name,
                        temperature=temperature
                    )

                    # Create RAG chain with memory
                    rag_chain = create_rag_chain(
                        st.session_state.retriever,
                        llm,
                        st.session_state.chat_history
                    )

                    # Generate response
                    response = rag_chain.invoke(
                        {"question": question},
                        config={
                            "configurable": {
                                "session_id": "streamlit-session"
                            }
                        }
                    )

                st.markdown(response)

                # Save assistant response for UI
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:

                st.error(f"Error generating answer: {e}")
