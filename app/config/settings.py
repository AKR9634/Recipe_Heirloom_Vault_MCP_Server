from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    database_url: str  # required: set DATABASE_URL in .env or the host's environment
    mcp_server_name: str = "Recipe Heirloom Vault"
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    huggingfacehub_api_token: str = ""
    openrouter_api_key: str = ""
    food_analysis_model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    nvidia_api_key: str= ""
    openrouter_embedding_model: str = "nvidia/nemotron-3.5-embed-1b:free"


@lru_cache
def get_settings() -> Settings:
    return Settings()
