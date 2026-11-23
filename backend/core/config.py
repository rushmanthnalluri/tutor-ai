from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    mongodb_url: str
    mongodb_name: str
    jwt_secret: str
    frontend_url: str
    gemini_api_key: str
    gemini_model: str

    model_config = SettingsConfigDict(env_file=".env")


settings = Config()
