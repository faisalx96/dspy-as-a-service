"""
Dataset loading and column mapping component.
"""
from typing import Optional
import streamlit as st
import pandas as pd

from src.services import load_dataset


def _init_dataset_state():
    """Initialize session state for dataset handling."""
    if "dataset_df" not in st.session_state:
        st.session_state["dataset_df"] = None
    if "dataset_loaded" not in st.session_state:
        st.session_state["dataset_loaded"] = False
    if "column_mapping" not in st.session_state:
        st.session_state["column_mapping"] = {}
    if "dataset_ratio" not in st.session_state:
        st.session_state.dataset_ratio = 0.3


def _update_column_mapping(field_name: str, io_type: str):
    """
    Copy the widget value into the mapping dict.
    
    Args:
        field_name: Name of the field being mapped
        io_type: Either "input" or "output"
    """
    w_key = f"map_{io_type}_{field_name}"
    selected_value = st.session_state[w_key]
    st.session_state["column_mapping"][f"{io_type}_{field_name}"] = selected_value


def render_dataset_section() -> Optional[str]:
    """
    Render the dataset loading and mapping section.
    
    Returns:
        The dataset name if entered, None otherwise
    """
    _init_dataset_state()
    
    dataset_name = st.text_input("📚 Enter your Langfuse dataset name:")
    
    st.session_state.dataset_ratio = st.number_input(
        "Enter test set percentage. Ex: 0.3",
        min_value=0.1,
        max_value=0.9,
        value=0.3
    )
    
    if st.button("📂 Load Dataset from Langfuse"):
        if not dataset_name:
            st.warning("Please enter a dataset name first.")
            return dataset_name
        
        with st.spinner("Loading dataset..."):
            df = load_dataset(dataset_name)
        
        if df.empty:
            st.error("❌ No data found.")
            return dataset_name
        
        st.session_state["dataset_df"] = df
        st.session_state["dataset_loaded"] = True
        st.success(f"✅ Loaded {len(df)} records from Langfuse dataset '{dataset_name}'")
    
    if st.session_state["dataset_loaded"]:
        _render_column_mapping()
    
    return dataset_name


def _render_column_mapping():
    """Render the column mapping interface."""
    df = st.session_state["dataset_df"]
    
    st.dataframe(df.head(10), use_container_width=True)
    st.subheader("Map Dataset Columns to Signature Fields:")
    
    dataset_columns = df.columns.tolist()
    
    # Map input fields
    for sig_input in st.session_state.get("signature_inputs", []):
        field_name = sig_input["name"]
        if not field_name:
            continue
            
        w_key = f"map_input_{field_name}"
        prev = st.session_state["column_mapping"].get(
            f"input_{field_name}",
            dataset_columns[0]
        )
        st.selectbox(
            f"Map dataset column to input field: **{field_name}**",
            options=dataset_columns,
            index=dataset_columns.index(prev) if prev in dataset_columns else 0,
            key=w_key,
            on_change=_update_column_mapping,
            args=(field_name, "input"),
        )
    
    # Map output fields
    for sig_output in st.session_state.get("signature_outputs", []):
        field_name = sig_output["name"]
        if not field_name:
            continue
            
        w_key = f"map_output_{field_name}"
        prev = st.session_state["column_mapping"].get(
            f"output_{field_name}",
            dataset_columns[0]
        )
        st.selectbox(
            f"Map dataset column to output field: **{field_name}**",
            options=dataset_columns,
            index=dataset_columns.index(prev) if prev in dataset_columns else 0,
            key=w_key,
            on_change=_update_column_mapping,
            args=(field_name, "output"),
        )
    
    st.info("Column mapping selections are saved automatically.")
    st.json(st.session_state["column_mapping"])

