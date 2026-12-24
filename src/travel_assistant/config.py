from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore": unknown keys in .env are skipped instead of crashing on start-up
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    qdrant_url: str = "http://localhost:6333"

    # LLM: "provider/model" in LiteLLM format, e.g. gemini/gemini-2.5-flash
    llm_model: str = "gemini/gemini-3.5-flash-lite"
    judge_model: str = ""          # model that grades answers in evals; empty = llm_model
    llm_api_key: str = ""          # Google AI Studio key (Gemini)
    groq_api_key: str = ""         # optional, for groq/... models


settings = Settings()