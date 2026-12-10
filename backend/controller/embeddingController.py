from fastapi import APIRouter, Depends, Request
from models.embeddingModel import VectorModel, VectorStoreModel
import service.embeddingService as vector
from service.jwtService import validateToken

router = APIRouter(prefix="/embedding", tags=["Embedding"])

@router.post("/similarity")
async def similarity(data: VectorModel, payload: dict=Depends(validateToken)):
    return await vector.analyzeSimilarity(data)

@router.post("/savevector")
async def saveVector(data: VectorStoreModel, request: Request, payload: dict=Depends(validateToken)):
    return await vector.storeVector(data, request.app.state.db)

