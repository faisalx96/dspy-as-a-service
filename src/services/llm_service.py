"""
Consolidated LLM service for creating and managing language models.
This replaces the duplicate implementations in backend/llm_adapter.py
and src/integrations/llm.py.
"""
import logging
from typing import Dict, List

import dspy

from src.config import settings

logger = logging.getLogger(__name__)


def get_allowed_models() -> Dict[str, str]:
    """
    Get the dictionary of allowed model keys to model paths.
    
    Returns:
        Dictionary mapping display names to model paths
    """
    return settings.allowed_models


def get_model_keys() -> List[str]:
    """
    Get the list of allowed model keys (display names).
    
    Returns:
        List of model key strings
    """
    return list(settings.allowed_models.keys())


def make_lm(model_key: str) -> dspy.LM:
    """
    Create a DSPy LM instance for the specified model.
    
    Args:
        model_key: The display name of the model (must be in allowed_models)
        
    Returns:
        Configured dspy.LM instance
        
    Raises:
        ValueError: If the model_key is not in the allowed models list
    """
    allowed = get_allowed_models()
    
    if model_key not in allowed:
        raise ValueError(
            f"Model '{model_key}' is not allowed. Allowed models: {list(allowed.keys())}"
        )
    
    model_str = allowed[model_key]
    logger.info(f"Creating LM for model: {model_key} ({model_str})")
    
    return dspy.LM(
        model=f"openai/{model_str}",
        base_url=settings.llm_url,
        api_key=settings.llm_api_key
    )


def validate_model_key(model_key: str) -> bool:
    """
    Check if a model key is valid.
    
    Args:
        model_key: The model key to validate
        
    Returns:
        True if the model key is valid
    """
    return model_key in get_allowed_models()

