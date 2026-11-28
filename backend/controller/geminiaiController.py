from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from models.aiModel import AIModel, videoModel
from service import geminiaiService as geminiai
from service.jwtService import validateToken

router = APIRouter(prefix="/gemini", tags=["Gemini AI Model"])


@router.post("/ai")
async def ai(data: AIModel, payload: dict = Depends(validateToken)):
    return await geminiai.generateResponse(data)


@router.post("/stream/ai")
async def streamai(data: AIModel, payload: dict = Depends(validateToken)):
    return StreamingResponse(geminiai.generateStreamResponse(data))

from fastapi import Form, UploadFile, File
from typing import Optional
from types import SimpleNamespace
@router.post("/image")
async def image(payload: dict = Depends(validateToken),
query: str = Form(...), language: str = Form("English"), image: Optional[UploadFile] = File(None)):
    data = SimpleNamespace(query=query, language=language)
    return await geminiai.generateResponseImage(data, image)


@router.post("/video/generate")
async def analyzeVideo(data: videoModel, payload: dict = Depends(validateToken)):
    return await geminiai.generateVideoResponse(data)

@router.post("/tokenize")
async def tokenize(data: AIModel, payload: dict = Depends(validateToken)):
    return await geminiai.analyzeTokenization(data)
