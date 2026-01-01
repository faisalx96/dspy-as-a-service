"""
LLM adapter module - re-exports from consolidated service.

This module is kept for backwards compatibility.
Use src.services.llm_service directly for new code.
"""
from src.services.llm_service import make_lm, get_allowed_models

# Re-export for backwards compatibility
ALLOWED_MODELS = get_allowed_models()

__all__ = ["make_lm", "ALLOWED_MODELS"]
