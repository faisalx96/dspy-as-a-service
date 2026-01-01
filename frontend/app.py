"""
DSPy-as-a-Service Streamlit Frontend.

This is the main entry point for the Streamlit UI.
Run with: streamlit run frontend/app.py
"""
import sys
import os
import time
import requests

import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services import get_model_keys
from frontend.components.sidebar import render_sidebar
from frontend.components.signature_builder import (
    render_signature_builder,
    render_metric_signature_builder,
)
from frontend.components.optimizer_settings import (
    render_optimizer_settings,
    render_metric_settings,
)
from frontend.components.dataset_mapper import render_dataset_section
from frontend.components.results_display import render_job_status

# Page configuration
st.set_page_config(
    page_title="DSPy Optimizer UI",
    page_icon="⚙️",
    layout="wide"
)

# Title and description
st.title("⚙️ DSPy-as-Service")
st.markdown("""
**What is DSPy?**  
It's a framework that treats prompt engineering as an optimization problem. 
It automates the process of finding the perfect instructions/prompt for your 
model and use case.
""")

# Render sidebar
backend_url = render_sidebar()

# Get available LLM models
LLM_KEYS = get_model_keys()

# Model selection
llm_choice = st.selectbox("Select a model to configure DSPy", LLM_KEYS)
st.markdown("""
This model will be responsible for generating candidate prompts (student model).
""")

# Signature builder
initial_instructions = render_signature_builder()

# Optimizer settings
optimizer, threads, steps = render_optimizer_settings(LLM_KEYS)

# Dataset section
dataset_name = render_dataset_section()

# Metric settings
metric_label = render_metric_settings()

# LLM Judge specific settings
if metric_label == "LLM judge":
    render_metric_signature_builder()


def _build_payload() -> dict:
    """Build the request payload for starting optimization."""
    return {
        "llm_model_key": llm_choice,
        "dataset_name": dataset_name,
        "initial_instructions": initial_instructions,
        "signature_inputs": st.session_state.signature_inputs,
        "signature_outputs": st.session_state.signature_outputs,
        "column_mapping": st.session_state.column_mapping,
        "eval_metric_label": st.session_state.metric_label,
        "num_threads": int(threads),
        "optimizer": st.session_state.optimizer,
        "auto": st.session_state.get("auto"),
        "reflection_minibatch_size": st.session_state.get("reflection_minibatch_size"),
        "teacher_lm_label": st.session_state.get("teacher_lm_label"),
        "dataset_ratio": st.session_state.dataset_ratio,
        "copro_breadth": st.session_state.get("copro_breadth", 10),
        "copro_depth": st.session_state.get("copro_depth", 3),
    }


def _validate_inputs() -> bool:
    """Validate inputs before starting optimization."""
    if not dataset_name:
        st.error("Please enter a dataset name.")
        return False
    
    if not st.session_state.signature_outputs:
        st.error("Please define at least one output field.")
        return False
    
    if not st.session_state.signature_outputs[0].get("name"):
        st.error("Please define at least one output field with a name.")
        return False
    
    return True


# Start optimization button
if st.button("🚀 Start Optimization", type="primary"):
    if _validate_inputs():
        payload = _build_payload()
        
        try:
            st.session_state.start_time = time.time()
            response = requests.post(
                f"{backend_url}/optimize/start",
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            st.session_state.job_id = response.json().get("job_id")
            st.success(f"Job started: {st.session_state.job_id}")
            st.rerun()
        except requests.exceptions.RequestException as e:
            st.error(f"Request to /optimize/start failed: {e}")

# Job status display
render_job_status(backend_url)
