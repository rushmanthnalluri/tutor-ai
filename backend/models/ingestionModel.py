
from pydantic import BaseModel,Field

class ingestionModel(BaseModel):
    chunkSize: int = Field(default=10,ge=1,le=50)
    chunkOverlap: int = Field(default=2,ge=0,le=20)

    