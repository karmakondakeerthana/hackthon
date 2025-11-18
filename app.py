import streamlit as st
import fitz                       # PyMuPDF
import faiss
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import numpy as np

# --------------------------------------------
# PAGE TITLE
# --------------------------------------------
st.title("📘 StudyMate – AI-Powered PDF Q&A System")

# --------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embedder = load_embedding_model()

# --------------------------------------------
# LOAD IBM GRANITE MODEL
# --------------------------------------------
@st.cache_resource
def load_granite_model():
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-h-1b")
    model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-1b")
    return tokenizer, model

tokenizer, granite = load_granite_model()

# --------------------------------------------
# PDF TEXT EXTRACTION
# --------------------------------------------
def extract_text_pymupdf(pdf_files):
    text = ""
    for pdf in pdf_files:
        doc = fitz.open(stream=pdf.read(), filetype="pdf")
        for page in doc:
            text += page.get_text()
    return text

# --------------------------------------------
# TEXT CHUNKING
# --------------------------------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

# --------------------------------------------
# BUILD FAISS INDEX
# --------------------------------------------
def build_faiss(chunks):
    embeddings = embedder.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))
    return index, embeddings

# --------------------------------------------
# IBM GRANITE ANSWER GENERATION
# --------------------------------------------
def generate_answer(question, context):
    messages = [
        {"role": "system", "content": "You are an academic Q&A assistant. Answer using the given context only."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt"
    ).to(granite.device)

    output_tokens = granite.generate(**inputs, max_new_tokens=200)
    answer = tokenizer.decode(output_tokens[0][inputs["input_ids"].shape[-1]:]).strip()
    return answer

# --------------------------------------------
# UI LAYOUT
# --------------------------------------------
uploaded_pdfs = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)

if uploaded_pdfs:
    st.success("PDFs uploaded successfully!")

    if st.button("Process PDFs"):
        with st.spinner("Extracting text..."):
            text = extract_text_pymupdf(uploaded_pdfs)

        with st.spinner("Chunking text..."):
            chunks = chunk_text(text)

        with st.spinner("Building FAISS index..."):
            index, embeddings = build_faiss(chunks)

        st.session_state["chunks"] = chunks
        st.session_state["index"] = index
        st.success("PDFs processed successfully!")

# --------------------------------------------
# QUESTION INPUT
# --------------------------------------------
if "index" in st.session_state:
    user_q = st.text_input("Ask a question about the PDF content:")

    if st.button("Get Answer"):
        if user_q.strip() == "":
            st.warning("Please type a question.")
        else:
            with st.spinner("Retrieving answer..."):
                # Search FAISS
                q_embed = embedder.encode([user_q]).astype("float32")
                distances, indices = st.session_state["index"].search(q_embed, 3)

                # Top 3 context chunks
                context = "\n\n".join([st.session_state["chunks"][i] for i in indices[0]])

                # Generate answer
                answer = generate_answer(user_q, context)

            st.subheader("📌 Answer")
            st.write(answer)

            st.subheader("📄 Retrieved Context")
            st.write(context)
