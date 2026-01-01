"""
Langfuse integration module - re-exports from consolidated service.

This module is kept for backwards compatibility.
Use src.services.langfuse_service directly for new code.
"""
from src.services.langfuse_service import load_dataset

# Re-export with original name for backwards compatibility
load_dataset_from_langfuse = load_dataset

__all__ = ["load_dataset_from_langfuse", "load_dataset"]
