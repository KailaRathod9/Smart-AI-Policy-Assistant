
import streamlit as st
from pathlib import Path
from rag_pipeline import PolicyRAG

# Project PDF location
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "documents" / "company_policy.pdf"

st.set_page_config(
    page_title="Smart AI Policy Assistant",
    page_icon="📘"
)

st.title("📘 Smart AI Policy Assistant")
st.write("Ask questions about your company policies.")

# Check PDF
if not PDF_PATH.exists():
    st.error("company_policy.pdf not found in documents folder.")
    st.stop()

# Load RAG only once
@st.cache_resource
def load_assistant():
    assistant = PolicyRAG(
        str(PDF_PATH),
        chunk_size=250,
        chunk_overlap=50,
        top_k=3
    )

    # Important: Load PDF, split into chunks,
    # and generate embeddings before asking questions.
    assistant.ingest()

    return assistant


with st.spinner("Loading AI models and policy document..."):
    assistant = load_assistant()

st.success("Policy Assistant is ready!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User question
question = st.chat_input("Ask your question here...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Finding your answer..."):
            answer = assistant.ask(question)
            st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()
