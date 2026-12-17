from fastapi import APIRouter, Depends, Request
from models.ingestionModel import ingestionModel
import service.ingestionService as ingestionService
from service.jwtService import validateToken



router = APIRouter(prefix="/ingestion", tags=["Ingestion"])

@router.post("/loadBooks")
async def loadBooks(data: ingestionModel, request: Request,
                    payload: dict = Depends(validateToken)):
    return await ingestionService.loadBooksForIngestion(data, request.app.state.db)
    