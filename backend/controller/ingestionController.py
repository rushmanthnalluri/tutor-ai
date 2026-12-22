from fastapi import APIRouter, Depends, Request

from models.ingestionModel import IngestionSearchModel, ingestionModel
from service import ingestionService as ingestion
from service.jwtService import validateToken

router = APIRouter(
    prefix="/ingestion", tags=["Ingestion"], dependencies=[Depends(validateToken)]
)


@router.post("/loadBooks", include_in_schema=False)
@router.post("/loadbooks")
async def loadBooks(data: ingestionModel, request: Request):
    return await ingestion.loadBooksForIngestion(data, request.app.state.db)


@router.post("/storechunks")
async def storeChunks(data: ingestionModel, request: Request):
    state = request.app.state
    return await ingestion.storeChunksInChroma(data, state.db, state.chromaBookCollection)


@router.post("/search")
async def search(data: IngestionSearchModel, request: Request):
    return await ingestion.searchInChroma(data, request.app.state.chromaBookCollection)
