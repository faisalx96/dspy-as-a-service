"""
Langfuse backend module - re-exports from consolidated service.

This module is kept for backwards compatibility.
Use src.services.langfuse_service directly for new code.
"""
from src.services.langfuse_service import load_dataset as load_dataset_from_langfuse_backend

__all__ = ["load_dataset_from_langfuse_backend"]
