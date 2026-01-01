"""
Consolidated Langfuse service for dataset operations.
This replaces the duplicate implementations in backend/langfuse_backend.py
and src/integrations/langfuse.py.
"""
import logging
from typing import Any, Dict, List, Optional

import pandas as pd
from langfuse import Langfuse

from src.config import settings
from src.utils.data_loader import auto_flatten_json_columns

logger = logging.getLogger(__name__)

# Singleton client instance
_langfuse_client: Optional[Langfuse] = None


def get_langfuse_client() -> Langfuse:
    """
    Get or create the Langfuse client singleton.
    
    Returns:
        Configured Langfuse client
    """
    global _langfuse_client
    if _langfuse_client is None:
        _langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        logger.info("Langfuse client initialized")
    return _langfuse_client


def load_dataset(dataset_name: str) -> pd.DataFrame:
    """
    Load and process a dataset from Langfuse.
    
    Args:
        dataset_name: Name of the dataset in Langfuse
        
    Returns:
        Processed DataFrame with flattened JSON columns
        
    Raises:
        ValueError: If the dataset cannot be loaded
    """
    logger.info(f"Loading dataset '{dataset_name}' from Langfuse")
    
    client = get_langfuse_client()
    lf_ds = client.get_dataset(dataset_name)
    
    rows: List[Dict[str, Any]] = []
    for item in lf_ds.items:
        row = {
            "Item Id": getattr(item, "id", None),
            "Input": getattr(item, "input", "") or "",
            "Expected Output": getattr(item, "expected_output", "") or "",
        }
        
        # Flatten metadata fields
        meta = getattr(item, "metadata", {}) or {}
        if isinstance(meta, dict):
            for k, v in meta.items():
                row[f"Metadata_{k}"] = v
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    if df.empty:
        logger.warning(f"Dataset '{dataset_name}' is empty")
        return df
    
    # Process Expected Output column for mixed types
    df = _process_expected_output(df)
    
    # Flatten JSON columns
    df = auto_flatten_json_columns(df)
    
    logger.info(f"Loaded {len(df)} items from dataset '{dataset_name}'")
    return df


def _process_expected_output(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process the Expected Output column to handle mixed types.
    
    Args:
        df: DataFrame with Expected Output column
        
    Returns:
        DataFrame with processed Expected Output column
    """
    if "Expected Output" not in df.columns:
        return df
    
    # Replace NaN with '0' and strip whitespace
    df["Expected Output"] = df["Expected Output"].fillna("0").astype(str).str.strip()
    
    # Identify numeric values
    numeric_mask = pd.to_numeric(df["Expected Output"], errors="coerce").notna()
    
    # Convert numeric values to int64
    df.loc[numeric_mask, "Expected Output"] = (
        pd.to_numeric(df.loc[numeric_mask, "Expected Output"], errors="coerce")
        .fillna(0)
        .astype("int64")
    )
    
    # Ensure non-numeric values remain strings
    df.loc[~numeric_mask, "Expected Output"] = df.loc[~numeric_mask, "Expected Output"].astype(str)
    
    # Ensure final column is object dtype for mixed types
    df["Expected Output"] = df["Expected Output"].astype(object)
    
    return df


def get_dataset_columns(dataset_name: str) -> List[str]:
    """
    Get the column names for a dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        List of column names
    """
    df = load_dataset(dataset_name)
    return list(df.columns)

