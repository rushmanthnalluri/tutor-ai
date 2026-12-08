#autoregressiveController.py

from fastapi import APIRouter, Depends
from models.autoregressiveModel import AutoregressiveModel
import service.autoregressiveService as autoregressive
from service.jwtService import validateToken

router = APIRouter(prefix="/autoregressive", tags=["Autoregressive"])

@router.post("/predict")
async def predict(data: AutoregressiveModel, payload:dict=Depends(validateToken)):
    return await autoregressive.analyzeAutoregressive(data)#autoregressiveController.py

from fastapi import APIRouter, Depends
from models.autoregressiveModel import AutoregressiveModel
import service.autoregressiveService as autoregressive
from service.jwtService import validateToken

router = APIRouter(prefix="/autoregressive", tags=["Autoregressive"])

@router.post("/predict")
async def predict(data: AutoregressiveModel, payload:dict=Depends(validateToken)):
    return await autoregressive.analyzeAutoregressive(data)

@router.post("/generateQKV")
async def predict(data: AutoregressiveModel, payload:dict=Depends(validateToken)):
    return await autoregressive.analyzeSelfAttention(data)