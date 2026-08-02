
import streamlit as st
from embedding import create_query_embedding 
from vector_store import load_index, search
from llm import ask_llm
import os
import pickle
from pdf_reader import read_pdf
from chunker import create_chunks
from embedding import create_embeddings
from vector_store import save_index, create_index

st.title("📄 LocalRAG")


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file:
    os.makedirs("uploads", exist_ok=True)
    pdf_path = os.path.join("uploads", uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success("PDF uploaded successfully!")
    

    if st.button("Build Index"):       
        with st.spinner("Building index..."):
            #read the PDF
            text = read_pdf(pdf_path)

            #create chunks
            # chunks , metadata = create_chunks(text) 
            result = create_chunks(text) 

            chunks, metadata = result 
            #create embeddings
            embeddings = create_embeddings(chunks)

            #create index
            index = create_index(embeddings)

            #save index
            save_index(index, "storage/index.faiss")

            #save chunks
            with open("storage/chunks.pkl", "wb") as f:
                pickle.dump(chunks, f)

            #save meta data
            with open("storage/metadata.pkl", "wb") as f:
                pickle.dump(chunks,f)

        st.write("Index built successfully!")
    
    
    
    
# Load only once
@st.cache_resource
def load_data():

    index = load_index("storage/index.faiss")

    with open("storage/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    return index, chunks


index, chunks = load_data()

query = st.text_input("Ask your question")

if st.button("Ask"):
    with st.spinner("🤖 Thinking..."):
        query_embedding = create_query_embedding(query)

        scores, indices = search(index, query_embedding)

        st.subheader("Retrieved Chunks")

        for i, idx in enumerate(indices[0]):

            with st.expander(f"Chunk {i+1}"):

                st.write(f"Similarity : {scores[0][i]:.3f}")

                st.write(chunks[idx])
            
        context = ""

        for idx in indices[0]:
            context += chunks[idx]
            context += "\n\n"

        prompt = f"""
        You are a PDF Question Answering Assistant.

        You MUST answer ONLY from the context below.

        Rules:
        - Do NOT use your own knowledge.
        - Do NOT guess.
        - Do NOT invent examples.
        - If the answer is not completely present in the context, reply ONLY:

        "I couldn't find the answer in the uploaded PDF." 

        Context:
        {context}

        Question:
        {query}

        Answer:
        """
        best_score = scores[0][0]

        if best_score < 0.45:
            st.warning("I couldn't find the answer in the uploaded PDF.")
        else:
            answer = ask_llm(prompt) 

        st.subheader("Answer")

        st.write(answer)