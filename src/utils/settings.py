"""
Settings module - re-exports from consolidated config.

This module is kept for backwards compatibility.
Use src.config directly for new code.
"""
from src.config import settings

# Re-export settings as module-level variables for backwards compatibility
LLM_URL = settings.llm_url
LLM_API_KEY = settings.llm_api_key
LANGFUSE_SECRET_KEY = settings.langfuse_secret_key
LANGFUSE_PUBLIC_KEY = settings.langfuse_public_key
LANGFUSE_HOST = settings.langfuse_host

__all__ = [
    "LLM_URL",
    "LLM_API_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_HOST",
]
