import streamlit as st
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="College Notes AI Chatbot", page_icon="📚", layout="wide")
st.title("📚 AI Chatbot for College Notes")
st.write("Upload a PDF, ask a question, and find the most relevant parts of your notes.")

@st.cache_resource
def load_model():
    # Downloads this small model the first time the app runs.
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def extract_pages(pdf_file):
    """Return a list of (page_number, page_text) tuples."""
    pages = []
    pdf_bytes = pdf_file.getvalue()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_index, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append((page_index + 1, text))
    return pages

def split_into_chunks(pages, words_per_chunk=180, overlap=35):
    """Split page text into small overlapping chunks and keep page numbers."""
    chunks = []
    for page_number, page_text in pages:
        words = page_text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            part = words[start:start + words_per_chunk]
            chunks.append({"page": page_number, "text": " ".join(part)})
            if start + words_per_chunk >= len(words):
                break
            start += words_per_chunk - overlap
    return chunks

def retrieve_answers(question, chunks, model, top_k=3):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True)
    query_embedding = model.encode([question], normalize_embeddings=True)[0]
    scores = np.dot(embeddings, query_embedding)
    best_indices = np.argsort(scores)[::-1][:top_k]
    return [(chunks[int(i)], float(scores[int(i)])) for i in best_indices]

uploaded_pdf = st.file_uploader("Upload your college notes (PDF)", type=["pdf"])

if uploaded_pdf:
    try:
        pages = extract_pages(uploaded_pdf)
        if not pages:
            st.error("No selectable text found. This may be a scanned PDF; OCR support is not included in this starter version.")
            st.stop()

        chunks = split_into_chunks(pages)
        st.success(f"PDF loaded: {len(pages)} pages with text, {len(chunks)} searchable sections.")
        with st.spinner("Loading the language embedding model (first run may take a little while)..."):
            model = load_model()

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for item in st.session_state.chat_history:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])

        question = st.chat_input("Ask something from your notes...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching your notes..."):
                    results = retrieve_answers(question, chunks, model)
                st.markdown("### Relevant content from your notes")
                st.caption("This starter version retrieves matching passages; it does not invent a full answer.")
                for index, (chunk, score) in enumerate(results, start=1):
                    st.markdown(f"**Result {index} · Page {chunk['page']} · Match score {score:.2f}**")
                    st.write(chunk["text"])
                    st.divider()

                response = "\n\n".join(
                    [f"**Result {i} · Page {c['page']}**\n{c['text']}" for i, (c, _) in enumerate(results, start=1)]
                )
            st.session_state.chat_history.append({"role": "assistant", "content": response})
    except Exception as exc:
        st.error("Something went wrong while reading the PDF or loading the model.")
        st.exception(exc)
else:
    st.info("Start by uploading a text-based PDF. Your PDF is processed by this app session; do not upload private or confidential documents.")
    st.markdown("**Example questions**")
    st.markdown("- What is artificial intelligence?\n- Explain the main points of Unit 1.\n- Which page discusses machine learning?")
