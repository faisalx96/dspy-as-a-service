"""
Optimizer settings component for COPRO and GEPA configuration.
"""
from typing import List, Tuple
import streamlit as st


def render_optimizer_settings(llm_keys: List[str]) -> Tuple[str, int, int]:
    """
    Render the optimizer selection and settings.
    
    Args:
        llm_keys: List of available LLM model keys
        
    Returns:
        Tuple of (optimizer, num_threads, num_steps)
    """
    st.subheader("Select DSPy Optimizer")
    
    st.markdown("""
    **COPRO:** Takes your initial prompt, rewrites it into several new variations, 
    tests them against your metric, and keeps the best one.

    **GEPA:** Uses evolutionary concepts like mutation and a "reflection" model 
    to analyze why a prompt failed. It then evolves new, smarter prompts to fix 
    those specific mistakes.
    """)
    
    optimizer = st.selectbox("DSPy Optimizer", ["COPRO", "GEPA"])
    st.session_state.optimizer = optimizer
    
    if optimizer == "GEPA":
        _render_gepa_settings(llm_keys)
    else:
        _render_copro_settings()
    
    # Optimization parameters
    steps = st.number_input("Optimization steps", min_value=1, max_value=200, value=10)
    threads = st.number_input("Threads", min_value=1, max_value=32, value=4)
    
    return optimizer, threads, steps


def _render_gepa_settings(llm_keys: List[str]) -> None:
    """Render GEPA-specific settings."""
    st.text("✏️ Enter GEPA settings")
    
    if "auto" not in st.session_state:
        st.session_state.auto = "light"
    if "reflection_minibatch_size" not in st.session_state:
        st.session_state.reflection_minibatch_size = 4
    if "teacher_lm_label" not in st.session_state:
        st.session_state.teacher_lm_label = llm_keys[0] if llm_keys else ""
    
    st.session_state.teacher_lm_label = st.selectbox(
        "Choose a teacher model",
        llm_keys
    )
    st.session_state.auto = st.selectbox(
        "Optimization budget (auto)",
        ["light", "medium", "heavy"]
    )
    st.session_state.reflection_minibatch_size = st.number_input(
        "Reflection minibatch size",
        min_value=1,
        max_value=50,
        value=4
    )


def _render_copro_settings() -> None:
    """Render COPRO-specific settings."""
    st.text("✏️ Enter COPRO settings")
    
    if "copro_breadth" not in st.session_state:
        st.session_state.copro_breadth = 10
    if "copro_depth" not in st.session_state:
        st.session_state.copro_depth = 3
    
    st.session_state.copro_breadth = st.number_input(
        "Enter breadth (number of instruction candidates to generate each iteration)",
        min_value=1,
        max_value=20,
        value=10
    )
    st.session_state.copro_depth = st.number_input(
        "Enter depth (number of optimization rounds/iterations)",
        min_value=1,
        max_value=10,
        value=3
    )


def render_metric_settings() -> str:
    """
    Render the evaluation metric settings.
    
    Returns:
        The selected metric label
    """
    st.subheader("Evaluation Settings")
    
    metric_label = st.selectbox(
        "Metric",
        ["Exact match English", "Exact match Arabic", "LLM judge", "Cosine similarity"]
    )
    st.session_state.metric_label = metric_label
    
    return metric_label

