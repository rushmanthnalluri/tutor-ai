from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    mongodb_url: str
    mongodb_name: str
    jwt_secret: str
    frontend_url: str
    gemini_api_key: str
    gemini_model: str
    input_price_per_million: float 
    output_price_per_million: float 
    context_window: int 

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[1] / ".env")


settings = Config()
