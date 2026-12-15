from fastapi import APIRouter, Depends, Request
from models.embeddingModel import VectorModel, VectorStoreModel, VectorSearchModel
import service.embeddingService as vector
from service.jwtService import validateToken

router = APIRouter(prefix="/embedding", tags=["Embedding"])

@router.post("/similarity")
async def similarity(data: VectorModel, payload: dict=Depends(validateToken)):
    return await vector.analyzeSimilarity(data)

@router.post("/savevector")
async def saveVector(data: VectorStoreModel, request: Request, payload: dict=Depends(validateToken)):
    return await vector.storeVector(data, request.app.state.db)

@router.post("/searchvector")
async def searchVector(data: VectorSearchModel, request: Request, payload: dict=Depends(validateToken)):
    return await vector.searchVector(data, request.app.state.db)

@router.post("/tfidfsearch")
async def tfidfSearch(data: VectorSearchModel, request: Request, payload: dict=Depends(validateToken)):
    return await vector.tfidfSearch(data, request.app.state.db)

@router.post("/bm25search")
async def bm25Search(data:VectorSearchModel, request: Request, payload: dict=Depends(validateToken)):
    return await vector.searchBM25(data, request.app.state.db)