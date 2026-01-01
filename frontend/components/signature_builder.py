"""
Signature builder component for defining input/output fields.
"""
from typing import List, Dict
import streamlit as st


def _init_session_state():
    """Initialize session state for signature fields."""
    if "signature_inputs" not in st.session_state:
        st.session_state.signature_inputs = [{"name": "", "desc": ""}]
    if "signature_outputs" not in st.session_state:
        st.session_state.signature_outputs = [{"name": "", "desc": ""}]


def _render_field_list(
    field_list: List[Dict[str, str]],
    field_type: str,
    label_prefix: str,
    color_emoji: str
) -> None:
    """
    Render a list of input or output fields.
    
    Args:
        field_list: List of field dictionaries
        field_type: Either "input" or "output"
        label_prefix: Prefix for the section label
        color_emoji: Emoji to use for the section
    """
    st.markdown(f"### {color_emoji} {label_prefix} Fields")
    
    for i, field in enumerate(field_list):
        cols = st.columns([2, 2, 1])
        with cols[0]:
            field_list[i]["name"] = st.text_input(
                f"{label_prefix} name {i+1}",
                field["name"],
                key=f"{field_type}_name_{i}"
            )
        with cols[1]:
            field_list[i]["desc"] = st.text_input(
                f"{label_prefix} desc {i+1}",
                field["desc"],
                key=f"{field_type}_desc_{i}"
            )
        with cols[2]:
            # Don't allow removing the last field
            disabled = len(field_list) == 1
            if st.button("❌", key=f"rm_{field_type}_{i}", disabled=disabled):
                field_list.pop(i)
                st.rerun()
    
    if st.button(f"➕ Add {label_prefix}"):
        field_list.append({"name": "", "desc": ""})
        st.rerun()


def render_signature_builder() -> str:
    """
    Render the signature builder section.
    
    Returns:
        The initial instructions from user input
    """
    _init_session_state()
    
    st.subheader("✏️ Define Initial Prompt and Input and Output Fields")
    
    initial_instructions = st.text_area(
        "🔹 Initial Instructions / Prompt",
        value="",
        height=100
    )
    
    _render_field_list(
        st.session_state.signature_inputs,
        "input",
        "Input",
        "🟢"
    )
    
    _render_field_list(
        st.session_state.signature_outputs,
        "output",
        "Output",
        "🔵"
    )
    
    return initial_instructions


def render_metric_signature_builder() -> None:
    """Render the metric signature builder for LLM Judge metric."""
    st.text("✏️ Define LLM judge metric signature fields")
    
    if "metric_initial_instructions" not in st.session_state:
        st.session_state.metric_initial_instructions = ""
    if "metric_signature_inputs" not in st.session_state:
        st.session_state.metric_signature_inputs = [{"name": "", "desc": ""}]
    if "metric_signature_outputs" not in st.session_state:
        st.session_state.metric_signature_outputs = [{"name": "", "desc": ""}]

    st.session_state.metric_initial_instructions = st.text_area(
        "🔹 LLM Judge metric initial instructions",
        value="",
        height=100
    )

    # Metric input fields
    st.text("### 🟢 Metric Input Fields")
    for i, field in enumerate(st.session_state.metric_signature_inputs):
        cols = st.columns([2, 2, 1])
        with cols[0]:
            st.session_state.metric_signature_inputs[i]["name"] = st.text_input(
                f"Input name {i+1}",
                field["name"],
                key=f"metric_input_name_{i}"
            )
        with cols[1]:
            st.session_state.metric_signature_inputs[i]["desc"] = st.text_input(
                f"Input desc {i+1}",
                field["desc"],
                key=f"metric_input_desc_{i}"
            )
        with cols[2]:
            disabled = len(st.session_state.metric_signature_inputs) == 1
            if st.button("❌", key=f"metric_rm_in_{i}", disabled=disabled):
                st.session_state.metric_signature_inputs.pop(i)
                st.rerun()
    
    if st.button("➕ Add Metric Input"):
        st.session_state.metric_signature_inputs.append({"name": "", "desc": ""})
        st.rerun()

    # Metric output fields
    st.text("### 🔵 Metric Output Fields")
    for i, field in enumerate(st.session_state.metric_signature_outputs):
        cols = st.columns([2, 2, 1])
        with cols[0]:
            st.session_state.metric_signature_outputs[i]["name"] = st.text_input(
                f"Output name {i+1}",
                field["name"],
                key=f"metric_output_name_{i}"
            )
        with cols[1]:
            st.session_state.metric_signature_outputs[i]["desc"] = st.text_input(
                f"Output desc {i+1}",
                field["desc"],
                key=f"metric_output_desc_{i}"
            )
        with cols[2]:
            if st.button("❌", key=f"metric_rm_out_{i}"):
                st.session_state.metric_signature_outputs.pop(i)
                st.rerun()
    
    if st.button("➕ Add Metric Output"):
        st.session_state.metric_signature_outputs.append({"name": "", "desc": ""})
        st.rerun()

