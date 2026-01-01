"""
Results display components for showing job status and examples.
"""
from typing import Dict, List, Any, Optional
import time
import requests
import streamlit as st


def _init_results_state():
    """Initialize session state for results display."""
    defaults = {
        "job_id": None,
        "baseline_score": None,
        "optimized_score": None,
        "optimized_instructions": None,
        "correct_examples": [],
        "wrong_examples": [],
        "baseline_correct_examples": [],
        "baseline_wrong_examples": [],
        "optimized_correct_examples": [],
        "optimized_wrong_examples": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_example_display(examples: List[Dict[str, Any]], title: str) -> None:
    """
    Render a list of examples (correct or wrong).
    
    Args:
        examples: List of example dictionaries
        title: Title for the section (e.g., "✅ Correct Examples")
    """
    if not examples:
        st.info(f"No {title.lower().replace('✅ ', '').replace('❌ ', '')} found.")
        return
    
    st.subheader(title)
    
    for i, ex in enumerate(examples):
        with st.expander(f"Example {i+1}", expanded=False):
            # Render gold answer
            gold = ex.get("gold")
            if isinstance(gold, dict):
                for k, v in gold.items():
                    st.markdown(f"**{k}:** {v}")
            else:
                st.markdown(f"**Gold:** {gold}")
            
            # Render prediction
            pred = ex.get("pred")
            if isinstance(pred, dict):
                for k, v in pred.items():
                    st.markdown(f"**pred_{k}:** {v}")
            else:
                st.markdown(f"**pred_item:** {pred}")
            
            # Render correctness
            correct = ex.get("correct")
            if isinstance(correct, dict):
                for k, v in correct.items():
                    st.markdown(f"**{k}:** {v}")
            else:
                st.markdown(f"**correct:** {correct}")
            
            st.divider()


def _render_score_column(
    score: Optional[float],
    title: str,
    correct_examples: List[Dict],
    wrong_examples: List[Dict]
) -> None:
    """
    Render a score column with examples.
    
    Args:
        score: The score value
        title: Title for the column
        correct_examples: List of correct examples
        wrong_examples: List of wrong examples
    """
    if score is not None:
        with st.expander(f"{title}: {score}", expanded=True):
            st.metric("Score", value=score)
            render_example_display(correct_examples, "✅ Correct Examples")
            render_example_display(wrong_examples, "❌ Wrong Examples")
    else:
        st.metric(f"{title}:", value="Not available")


def render_job_status(backend_url: str) -> None:
    """
    Render the job status section.
    
    Args:
        backend_url: URL of the backend API
    """
    _init_results_state()
    
    st.divider()
    st.subheader("Job Status")
    
    if not st.session_state.job_id:
        st.info("No job started yet.")
        return
    
    try:
        response = requests.get(
            f"{backend_url}/optimize/status/{st.session_state.job_id}",
            timeout=160
        )
        response.raise_for_status()
        status = response.json()
        
        result = status.get("result") or {}
        job_state = status.get("status")
        baseline_ready = result.get("baseline_score") is not None
        optimized_ready = result.get("optimized_score") is not None or job_state == "done"
        
        # Handle different states
        if not baseline_ready:
            st.info("Running baseline...")
            time.sleep(1.2)
            st.rerun()
        elif baseline_ready and not optimized_ready:
            st.success("Baseline complete!")
            st.info("Optimization running...")
        
        # Job summary
        with st.expander("Job Summary", expanded=True):
            st.write({
                "status": status.get("status"),
                "baseline_score": result.get("baseline_score"),
                "optimized_score": result.get("optimized_score"),
                "dataset_size": result.get("dataset_size"),
                "train_size": result.get("train_size"),
                "test_size": result.get("test_size"),
                "optimizer": result.get("optimizer"),
                "model_used": result.get("model_used"),
            })
        
        # Store results in session
        st.session_state.baseline_score = result.get("baseline_score")
        st.session_state.baseline_correct_examples = result.get("baseline_correct_examples", [])
        st.session_state.baseline_wrong_examples = result.get("baseline_wrong_examples", [])
        st.session_state.optimized_score = result.get("optimized_score")
        st.session_state.optimized_correct_examples = result.get("optimized_correct_examples", [])
        st.session_state.optimized_wrong_examples = result.get("optimized_wrong_examples", [])
        st.session_state.optimized_instructions = result.get("optimized_instructions")
        
        # Render columns for baseline/optimized
        col1, col2 = st.columns(2)
        
        with col1:
            _render_score_column(
                st.session_state.baseline_score,
                "📊 Baseline Score",
                st.session_state.baseline_correct_examples,
                st.session_state.baseline_wrong_examples
            )
        
        with col2:
            if optimized_ready:
                _render_score_column(
                    st.session_state.optimized_score,
                    "🚀 Optimized Score",
                    st.session_state.optimized_correct_examples,
                    st.session_state.optimized_wrong_examples
                )
            else:
                st.metric("Optimized Score:", value="Not available")
        
        # Optimized instructions
        if st.session_state.optimized_instructions:
            st.divider()
            st.subheader("Optimized Instructions")
            st.code(st.session_state.optimized_instructions)
        
        # Continue polling if not done
        if baseline_ready and not optimized_ready:
            time.sleep(2)
            st.rerun()
    
    except Exception as e:
        st.error(f"Status error: {e}")

