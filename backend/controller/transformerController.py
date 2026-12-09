from fastapi import APIRouter, Depends
from models.transformerModel import TransformerModel
from service import transformerService as transformer
from service.jwtService import validateToken

router = APIRouter(prefix="/transformer", tags=["Transformers"])


@router.post("/bertencoder")
async def bertEncoder(
    data: TransformerModel,
    _payload: dict = Depends(validateToken),
):
    return await transformer.analyzeBERTEncoder(data)

@router.post("/t5")
async def t5(
    data: TransformerModel,
    _payload: dict = Depends(validateToken),
):
    return await transformer.analyzeT5(data)