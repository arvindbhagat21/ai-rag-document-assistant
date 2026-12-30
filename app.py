import streamlit as st
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.append(str(SRC_DIR))

from main import process_document, ask_question


st.set_page_config(
    page_title="AI RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
.stButton button {
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


st.title("📚 AI RAG Document Assistant")

st.markdown(
    "### Chat with your documents using Retrieval-Augmented Generation"
)

st.caption(
    "Upload documents, ask questions, and get context-aware AI answers."
)

st.divider()


with st.sidebar:
    st.header("📁 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or DOCX files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.write(f"Selected files: {len(uploaded_files)}")

        if st.button("🚀 Process Documents", use_container_width=True):
            data_dir = Path("data")
            data_dir.mkdir(exist_ok=True)

            file_paths = []

            for uploaded_file in uploaded_files:
                file_path = data_dir / uploaded_file.name
                file_path.write_bytes(uploaded_file.getbuffer())
                file_paths.append(str(file_path))

            with st.spinner("Processing documents..."):
                st.session_state.vector_store = process_document(file_paths)

            st.session_state.chat_history = []
            st.success("Documents processed successfully!")


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


if "vector_store" in st.session_state:

    st.success("Your documents are ready. Ask a question below!")

    question = st.text_input(
        "💬 Ask a question about your documents",
        placeholder="Example: What is Retrieval-Augmented Generation?"
    )

    if st.button("Get Answer", type="primary") and question.strip():

        with st.spinner("Searching documents and generating answer..."):

            answer, retrieved_documents = ask_question(
                st.session_state.vector_store,
                question
            )

        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "sources": list(dict.fromkeys(
                doc["metadata"].get("source", "Unknown")
                for doc in retrieved_documents
            ))
        })

    if st.session_state.chat_history:

        st.divider()
        st.header("💡 Answer")

        latest = st.session_state.chat_history[-1]

        st.markdown(latest["answer"])

        st.subheader("📚 Sources")

        for source in latest["sources"]:
            st.write(f"• {source}")

        st.divider()
        st.header("🕘 Chat History")

        for item in reversed(st.session_state.chat_history):
            with st.expander(item["question"]):
                st.write(item["answer"])
                st.caption("Sources:")
                for source in item["sources"]:
                    st.write(f"• {source}")

else:
    st.info("👈 Upload your documents from the sidebar and click Process Documents.")