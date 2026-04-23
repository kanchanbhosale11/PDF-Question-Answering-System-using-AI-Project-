import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# -------------------------------
# Load models (cached)
# -------------------------------
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    generator = pipeline("text-generation", model="google/flan-t5-base")
    return embed_model, generator

embed_model, generator = load_models()

# -------------------------------
# Extract text from PDF
# -------------------------------
def extract_text(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# -------------------------------
# Chunk text
# -------------------------------
def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

# -------------------------------
# Create FAISS index
# -------------------------------
def create_index(chunks):
    embeddings = embed_model.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index, embeddings

# -------------------------------
# Retrieve relevant chunks
# -------------------------------
def retrieve(query, index, chunks, top_k=3):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)
    results = [chunks[i] for i in indices[0]]
    return results

# -------------------------------
# Generate answer
# -------------------------------
def generate_answer(query, context):
    prompt = f"""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {query}
    """
    response = generator(prompt, max_length=200)
    return response[0]['generated_text']

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📄 Simple PDF RAG Chatbot")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    text = extract_text(uploaded_file)
    chunks = chunk_text(text)

    index, embeddings = create_index(chunks)

    st.success("PDF processed! Ask your question below 👇")

    query = st.text_input("Ask a question")

    if query:
        retrieved_chunks = retrieve(query, index, chunks)
        context = " ".join(retrieved_chunks)

        answer = generate_answer(query, context)

        st.write("### Answer:")
        st.write(answer)