"""
Sidebar component for backend configuration.
"""
import streamlit as st


def render_sidebar() -> str:
    """
    Render the sidebar with backend configuration.
    
    Returns:
        The backend URL from user input
    """
    with st.sidebar:
        backend_url = st.text_input("Backend URL", "http://127.0.0.1:8000")
        st.caption("Make sure the FastAPI backend is running.")
    
    return backend_url

