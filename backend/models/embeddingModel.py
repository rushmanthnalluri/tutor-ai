from pydantic import BaseModel, Field

class VectorModel(BaseModel):
    text1: str = Field(min_length=1, max_length=2000)
    text2: str = Field(min_length=1, max_length=2000)

class VectorStoreModel(BaseModel):
    title: str = Field(min_length=1, max_length=2000)
    description: str = Field(min_length=1, max_length=2000)


