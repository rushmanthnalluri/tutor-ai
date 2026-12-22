from pathlib import Path

import chromadb

chromaClient = chromadb.PersistentClient(path=str(Path(__file__).resolve().parents[1] / "chroma_db"))

chromaBookCollection = chromaClient.get_or_create_collection(
    name="book_chunks",
    metadata={"hnsw:space": "cosine"}
)
