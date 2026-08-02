from pdf_reader import read_pdf
from chunker import create_chunks
from embedding import create_embeddings
from vector_store import create_index, save_index

import pickle

print("Reading PDF...")

text = read_pdf("sample.pdf")

print("Creating Chunks...")

chunks, metadata = create_chunks(text)

print("Creating Embeddings...")

embeddings = create_embeddings(chunks)

print("Creating FAISS Index...")

index = create_index(embeddings)

print("Saving Index...")

save_index(index, "storage/index.faiss")

print("Saving Chunks...")

with open("storage/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Saving Metadata...")

with open("storage/metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("Done!")