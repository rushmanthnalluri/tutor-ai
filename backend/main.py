from fastapi import FastAPI
from controller.init import (
    AuthRouter,
    AutoregressiveRouter,
    GeminiAIRouter,
    TransformerRouter,
    embeddingRouter,
    ingestionRouter,
)
from database.mongodb import lifespan
from core.config import settings
from fastapi.middleware.cors import CORSMiddleware
from database.chromadb import chromaBookCollection

app = FastAPI(
    title="TutorAI Application",
    description="An AI-powered tutoring application that provides personalized learning experiences for students.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.chromaBookCollection = chromaBookCollection
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(AuthRouter)
app.include_router(GeminiAIRouter)
app.include_router(AutoregressiveRouter)
app.include_router(TransformerRouter)
app.include_router(embeddingRouter)
app.include_router(ingestionRouter)


@app.get("/home")
async def home():
    return {"message": "Home Page!"}


@app.get("/", tags=["Root"])
async def root():
    return {"message": "Welcome to TutorAI!"}
