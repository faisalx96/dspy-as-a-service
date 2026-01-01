"""
Data loading and transformation utilities.
"""
from typing import Dict, List, Any

import dspy
from dspy import Example
import pandas as pd


def auto_flatten_json_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Automatically detect and flatten JSON/dict columns in a DataFrame.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with JSON columns flattened
    """
    json_cols = [
        col for col in df.columns
        if df[col].apply(lambda x: isinstance(x, dict)).any()
    ]
    return flatten_json_columns(df, json_cols)


def flatten_json_columns(df: pd.DataFrame, json_cols: List[str]) -> pd.DataFrame:
    """
    Flatten JSON/dict columns into separate key-based columns.
    
    Args:
        df: Input DataFrame
        json_cols: List of column names containing JSON/dict data
        
    Returns:
        DataFrame with specified columns flattened
    """
    for col in json_cols:
        if col not in df.columns:
            continue
            
        if df[col].apply(lambda x: isinstance(x, dict)).any():
            expanded = pd.json_normalize(df[col]).add_prefix(f"{col}.")
            
            # Keep rows where flattening failed (non-dict values)
            mask = ~df[col].apply(lambda x: isinstance(x, dict))
            if mask.any():
                expanded.loc[mask, f"{col}.text"] = df.loc[mask, col]
            
            df = pd.concat([df.drop(columns=[col]), expanded], axis=1)
        else:
            # If all values are strings/numbers, just rename the column
            df.rename(columns={col: f"{col}.text"}, inplace=True)
    
    return df


def build_dspy_examples(
    df: pd.DataFrame,
    sig_inputs: List[Dict[str, str]],
    sig_outputs: List[Dict[str, str]],
    mapping: Dict[str, str]
) -> List[Example]:
    """
    Convert a DataFrame into a list of DSPy Example objects using user mapping.
    
    Args:
        df: Source DataFrame
        sig_inputs: List of input field definitions with 'name' keys
        sig_outputs: List of output field definitions with 'name' keys
        mapping: Dict mapping field names to DataFrame column names
        
    Returns:
        List of DSPy Example objects
    """
    examples = []
    
    for _, row in df.iterrows():
        # Build inputs dynamically
        input_data = {
            field["name"]: row[mapping[f"input_{field['name']}"]]
            for field in sig_inputs
            if field.get("name") and f"input_{field['name']}" in mapping
        }
        
        # Build outputs dynamically
        output_data = {
            field["name"]: row[mapping[f"output_{field['name']}"]]
            for field in sig_outputs
            if field.get("name") and f"output_{field['name']}" in mapping
        }
        
        # Create DSPy Example with input/output separation
        ex = dspy.Example(**input_data, **output_data).with_inputs(
            *[field["name"] for field in sig_inputs if field.get("name")]
        )
        examples.append(ex)
    
    return examples
