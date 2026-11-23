from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from models.aiModel import AIModel
from service import geminiaiService as geminiai
from service.jwtService import validateToken

router = APIRouter(prefix="/gemini", tags=["Gemini AI Model"])


@router.post("/ai")
async def ai(data: AIModel, payload: dict = Depends(validateToken)):
    return await geminiai.generateResponse(data)


@router.post("/stream/ai")
async def streamai(data: AIModel, payload: dict = Depends(validateToken)):
    return StreamingResponse(geminiai.generateStreamResponse(data))
