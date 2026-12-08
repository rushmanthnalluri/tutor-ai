from pydantic import BaseModel, Field


class TransformerModel(BaseModel):
    query: str = Field(min_length=1, max_length=2000)