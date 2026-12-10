from pydantic import BaseModel, Field

class VectorModel(BaseModel):
    text1: str = Field(min_length=1, max_length=2000)
    text2: str = Field(min_length=1, max_length=2000)

class VectorStoreModel(BaseModel):
    title: str = Field(min_length=1, max_length=2000)
    description: str = Field(min_length=1, max_length=2000)

class VectorSearchModel(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    topK: int = Field(default=2, ge=0, le=100)
    
