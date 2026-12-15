from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")
    database_url: str
    qdrant_url: str = "http://localhost:6333"
    llm_api_key: str = ""

settings = Settings()