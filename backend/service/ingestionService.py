import asyncio

from service.embeddingService import loadEmbeddingModel


async def loadBooksForIngestion(data, db):
    try:
        books = await db["books"].find({}, {"title": 1, "description": 1}).to_list(length=None)
        chunks = []
        validBooks = 0
        step = data.chunkSize - data.chunkOverlap
        for book in books:
            description = book.get("description")
            words = description.split() if isinstance(description, str) else []
            if not words:
                continue
            validBooks += 1
            for chunkIndex, start in enumerate(range(0, len(words), step)):
                end = start + data.chunkSize
                chunkWords = words[start:end]
                chunks.append({
                    "_id": str(book["_id"]),
                    "title": book.get("title") or "",
                    "chunkIndex": chunkIndex,
                    "text": " ".join(chunkWords),
                    "wordCount": len(chunkWords),
                })
                if end >= len(words):
                    break

        return {
            "status": True,
            "totalBooks": len(books),
            "validBooks": validBooks,
            "chunkOverlap": data.chunkOverlap,
            "chunkSize": data.chunkSize,
            "totalChunks": len(chunks),
            "chunks": chunks,
        }
    except Exception as e:
        return {"status": False, "message": str(e)}


def _store_chunks(chunks, collection):
    model = loadEmbeddingModel()
    # Bound memory use and stay below Chroma's per-request batch limit.
    for start in range(0, len(chunks), 256):
        batch = chunks[start:start + 256]
        documents = [chunk["text"] for chunk in batch]
        ids = [f"{chunk['_id']}_{chunk['chunkIndex']}" for chunk in batch]
        collection.upsert(
            ids=ids,
            embeddings=model.encode(documents).tolist(),
            documents=documents,
            metadatas=[
                {"chunkId": chunkId, "title": chunk["title"]}
                for chunkId, chunk in zip(ids, batch)
            ],
        )


async def storeChunksInChroma(data, db, chromaBookCollection):
    try:
        ingestionResult = await loadBooksForIngestion(data, db)
        if not ingestionResult["status"]:
            return ingestionResult
        chunks = ingestionResult["chunks"]
        if not chunks:
            return {"status": False, "message": "No chunks are available to store"}

        await asyncio.to_thread(_store_chunks, chunks, chromaBookCollection)
        return {
            "status": True,
            "message": "Chunks successfully stored in ChromaDB",
            "totalBooks": ingestionResult["totalBooks"],
            "validBooks": ingestionResult["validBooks"],
            "totalChunks": len(chunks),
        }
    except Exception as e:
        return {"status": False, "message": str(e)}


def _search_chunks(data, collection):
    matches = collection.query(
        query_embeddings=loadEmbeddingModel().encode([data.query]).tolist(),
        n_results=data.topK,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "chunkId": chunkId,
            "title": (metadata or {}).get("title", ""),
            "text": document,
            "distance": round(distance, 2),
        }
        for chunkId, metadata, document, distance in zip(
            matches["ids"][0], matches["metadatas"][0],
            matches["documents"][0], matches["distances"][0],
        )
    ]


async def searchInChroma(data, chromaBookCollection):
    try:
        results = await asyncio.to_thread(_search_chunks, data, chromaBookCollection)
        return {
            "status": True,
            "query": data.query,
            "topK": data.topK,
            "results": results,
        }
    except Exception as e:
        return {"status": False, "message": str(e)}
