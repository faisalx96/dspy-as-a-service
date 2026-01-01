"""
LLM integration module - re-exports from consolidated service.

This module is kept for backwards compatibility.
Use src.services.llm_service directly for new code.
"""
from src.services.llm_service import make_lm

# Re-export with original function signature
set_llm = make_lm

__all__ = ["set_llm", "make_lm"]
