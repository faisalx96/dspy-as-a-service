"""
Centralized configuration module for DSPy-as-a-Service.
All environment variables and settings are managed here.
"""
from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Environment
    env: str = Field(default="production", description="Environment (development/staging/production)")
    
    # LLM Configuration
    llm_url: str = Field(..., description="Base URL for the LLM API")
    llm_api_key: str = Field(..., description="API key for the LLM")
    
    # Embedding API (for cosine similarity)
    embedding_api_url: str = Field(
        default="https://llm.estishraf.gov.sa",
        description="Base URL for the embedding API"
    )
    embedding_api_key: str = Field(..., description="API key for embedding API")
    embedding_model: str = Field(
        default="ncai/allam-embedding",
        description="Model to use for embeddings"
    )
    
    # Langfuse Configuration
    langfuse_secret_key: str = Field(..., description="Langfuse secret key")
    langfuse_public_key: str = Field(..., description="Langfuse public key")
    langfuse_host: str = Field(..., description="Langfuse host URL")
    
    # CORS Configuration
    allowed_origins: List[str] = Field(
        default=["http://localhost:8501", "http://127.0.0.1:8501"],
        description="List of allowed CORS origins"
    )
    
    # Allowed LLM Models
    allowed_models: dict = Field(
        default={
            "Qwen2.5-72B-Instruct": "Qwen/Qwen2.5-72B-Instruct",
            "gpt-oss-120b": "openai/gpt-oss-120b",
            "Llama-4-Maverick-17B-128E-Instruct": "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            "Qwen3-Coder-30B-A3B-Instruct": "Qwen/Qwen3-Coder-30B-A3B-Instruct"
        },
        description="Dictionary of allowed LLM model keys to model paths"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """
    Returns cached settings instance.
    Use this function to access settings throughout the application.
    """
    return Settings()


# Convenience export for direct import
settings = get_settings()

