from embedding import create_query_embedding
from vector_store import load_index, search
from llm import ask_llm

import pickle

print("Loading FAISS Index...")

index = load_index("storage/index.faiss")

print("Loading Chunks...")

with open("storage/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

with open("storage/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

query = input("Ask your question: ")

query_embedding = create_query_embedding(query)

scores, indices = search(index, query_embedding)

context = ""

print("\nRetrieved Chunks\n")

for idx in indices[0]:

    print(metadata[idx])

    context += chunks[idx]
    context += "\n\n"


prompt = f"""
You are an AI assistant.

Answer ONLY using the provided context.

If the answer is not found in the context, say:
"I could not find the answer in the document."

Context:
{context}

Question:
{query}

Answer:
"""

answer = ask_llm(prompt)

print("\nAnswer:\n")
print(answer)