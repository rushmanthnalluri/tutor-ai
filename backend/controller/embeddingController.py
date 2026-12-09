from fastapi import APIRouter, Depends, Request
from models.embeddingModel import VectorModel
import service.embeddingService as vector
from service.jwtService import validateToken

router = APIRouter(prefix="/embedding", tags=["Embedding"])

@router.post("/similarity")
async def similarity(data: VectorModel, payload: dict=Depends(validateToken)):
    return await vector.analyzeSimilarity(data)