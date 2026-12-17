import re
async def loadBooksForIngestion(data, db):
    try:
        if data.chunkOverlap >= data.chunkSize:
            raise Exception("chunkOverlap must be less than chunkSize")
        books_collection = db["books"]
        books = await books_collection.find().to_list(length=None)
        chunks = []
        validBooks = 0
        for book in books:
            description = book["description"]
            description = re.sub(r'\s+', ' ', description).strip()
            if not description:
                continue
            validBooks += 1
            words = description.split()
            start = 0
            chunkIndex = 0
            while start < len(words):
                end = start + data.chunkSize
                chunkText = ' '.join(words[start:end])
                chunks.append({
                    "title": book.get("title", ""),
                    "chunkIndex": chunkIndex,
                    "text": chunkText,
                    "wordCount": len(chunkText.split())
                })
                chunkIndex += 1
                start += data.chunkSize - data.chunkOverlap
        return {
            
            "status": True,
            "totalBooks": len(books),
            "validBooks": validBooks,
            "chunkOverlap": data.chunkOverlap,
            "chunkSize": data.chunkSize,
            "totalChunks": len(chunks),
            "chunks": chunks
        }
    except Exception as e:
        return {"status": False, "message": str(e)}
