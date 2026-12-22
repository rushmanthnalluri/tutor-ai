
from pydantic import BaseModel, Field, model_validator


class ingestionModel(BaseModel):
    chunkSize: int = Field(default=10, ge=1, le=50)
    chunkOverlap: int = Field(default=2, ge=0, le=20)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.chunkOverlap >= self.chunkSize:
            raise ValueError("chunkOverlap must be less than chunkSize")
        return self


class IngestionSearchModel(BaseModel, str_strip_whitespace=True):
    query: str = Field(min_length=1, max_length=2000)
    topK: int = Field(default=3, ge=1, le=10)
