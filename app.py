from pdf_reader import read_pdf
from chunker import create_chunks
from embedding import create_embeddings, create_query_embedding
from vector_store import create_index, search
from llm import ask_llm

# Read PDF
text = read_pdf("sample.pdf")

# Create Chunks
chunks = create_chunks(text)

# Create Embeddings
embeddings = create_embeddings(chunks)

# Create FAISS Index
index = create_index(embeddings)

# User Query
query = input("Ask your question: ")

# Query Embedding
query_embedding = create_query_embedding(query)

# Search
scores, indices = search(index, query_embedding)

# Build Context
context = ""

for idx in indices[0]:
    context += chunks[idx]
    context += "\n\n"

# Prompt
prompt = f"""
You are an AI assistant.

Use ONLY the information provided in the context.

If the answer is not available in the context, say:
"I could not find the answer in the document."

Do not use your own knowledge.

Context:
{context}

Question:
{query}

Answer:
"""

# Ask LLM
answer = ask_llm(prompt)

print("\nAnswer:\n")
print(answer)