def create_chunks(text, chunk_size=500, overlap=100):

    chunks = []
    metadata = []

    start = 0
    chunk_id = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end]

        chunks.append(chunk)

        metadata.append({
            "chunk_id": chunk_id,
            "start": start,
            "end": end
        })

        chunk_id += 1

        start += chunk_size - overlap

    return chunks, metadata