import torch
import asyncio
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@lru_cache(maxsize=1)
def loadEmbeddingModel():
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    return model

def calculateSimilarity(data):
    model = loadEmbeddingModel()

    #Dense Embedding
    vectorA = model.encode(data.text1, convert_to_tensor=True)
    vectorB = model.encode(data.text2, convert_to_tensor=True)

    #Similarity
    similarity = torch.nn.functional.cosine_similarity(
        vectorA.unsqueeze(0), vectorB.unsqueeze(0))
    similarityScore = similarity.item()

    return {
        "status": True,
        "text1": data.text1,
        "text2": data.text2,
        "dimension" : {
            "vectorA": vectorA.shape[0],
            "vectorB": vectorB.shape[0]
        },
        "similarityScore": round(similarityScore, 2),
        "similarityPercentage": round(similarityScore * 100, 2),
        "embedding":{
            "vectorA": vectorA[:10].tolist(),
            "vectorB": vectorB[:10].tolist()
        }
    }
async def analyzeSimilarity(data):
    try:
        return await asyncio.to_thread(calculateSimilarity,data)
    except Exception as e:
        return{
            "status":False,
            "message":str(e)
        }

async def storeVector(data, db):
    try:
        model = loadEmbeddingModel()

        #Dense Embedding for book description
        descriptionVector = model.encode(
            data.description, convert_to_tensor=True
        )

        books_collection = db["books"]

        bookData = {
            "title": data.title,
            "description": data.description,
            "vector": descriptionVector.tolist(),
            "vectorsize": descriptionVector.shape[0],
            "modelname": "all-MiniLM-L6-v2"
        }

        await books_collection.insert_one(bookData)

        return {
            "status": True,
            "message": "Book details has been stored in the database"
        }
    except Exception as e:
        return {"status": False, "message": str(e)} 

async def searchVector(data, db):
    try:
        model = loadEmbeddingModel()

        # Generate query embedding
        queryVector = model.encode(data.query, convert_to_tensor=True)

        books_collection = db["books"]

        # Retrieve all books from MongoDB
        books = await books_collection.find().to_list(length=None)

        results = []

        # Calculate cosine similarity
        for book in books:
            descriptionVector = torch.tensor(book["vector"])

            similarity = torch.nn.functional.cosine_similarity(
                queryVector.unsqueeze(0),
                descriptionVector.unsqueeze(0)
            )

            similarityScore = similarity.item()

            results.append({
                "title": book["title"],
                "description": book["description"],
                "similarityScore": round(similarityScore, 4)
            })

        # Sort by similarity
        results.sort(key=lambda x: x["similarityScore"], reverse=True)

        return {
            "status": True,
            "query": data.query,
            "documentsCompared": len(books),
            "results": results[:data.topK]
        }

    except Exception as e:
        return {"status": False, "message": str(e)}    

async def tfidfSearch(data, db):
    try:

        vectorizer = TfidfVectorizer()
        
        #Books Collection Object
        books_collection = db["books"]

        #Retrive all books from MongoDB
        books = await books_collection.find().to_list(length=None)

        #Description list
        descriptions = [book["description"] for book in books]

        #Sparse Embedding for books based on description
        booksVector = vectorizer.fit_transform(descriptions)

        #Query Vector (Sparse Emdedding)
        queryVector = vectorizer.transform([data.query])

        #Calculate Similarity Score
        similarityScores = cosine_similarity(queryVector, booksVector)[0]

        result = []
        for index, book in enumerate(books):
            result.append({
                "title": book["title"],
                "description": book["description"],
                "rankingScore": round(similarityScores[index], 2)
            })

        result.sort(key=lambda x: x["rankingScore"], reverse=True)

        return{
            "status": True,
            "query": data.query,
            "documentsCompared": len(books),
            "result": result[:data.topK]
        }
    except Exception as e:
        return{"status": False, "message": str(e)}    

import re
from rank_bm25 import BM25Okapi
def tokenize(text):
    # Tokenize the text using regex to extract words
    return re.findall(r'\b\w+\b', text.lower())
async def searchBM25(data, db):
    try:
        #Books Collection Object
        books_collection = db["books"]

        #Retrive all books from MongoDB
        books = await books_collection.find().to_list(length=None)

        tokenizeBooks = [tokenize(book["description"]) for book in books]

        #Initialize BM25 model
        bm25 = BM25Okapi(tokenizeBooks)

        #Tokenize the query
        tokenizeQuery = tokenize(data.query)

        #Get scores for each document based on the query
        scores = bm25.get_scores(tokenizeQuery)

        result = []
        for index, book in enumerate(books):
            result.append({
                "title": book["title"],
                "description": book["description"],
                "rankingScore": round(scores[index], 2)
            })

        result.sort(key=lambda x: x["rankingScore"], reverse=True)

        return{
            "status": True,
            "query": data.query,
            "documentsCompared": len(books),
            "result": result[:data.topK]
        }
    except Exception as e:
        return{"status": False, "message": str(e)}
