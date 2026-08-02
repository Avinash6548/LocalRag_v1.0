import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def create_embeddings(chunks):

    # embeddings = model.encode(chunks)
    embeddings = model.encode(  chunks,  normalize_embeddings=True)

    embeddings = np.float32(embeddings)

    return embeddings


def create_query_embedding(query):

    # query_embedding = model.encode([query])
    query_embedding = model.encode([query],normalize_embeddings=True)

    query_embedding = np.float32(query_embedding)

    return query_embedding