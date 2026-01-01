"""
DSPy pipeline runner for baseline and optimization steps.
"""
import logging
import multiprocessing
import os
from typing import Any, Dict, Optional

import dspy
from dspy.evaluate import Evaluate
from dspy.evaluate.metrics import answer_exact_match
from sklearn.model_selection import train_test_split

from src.config import settings
from src.services import load_dataset, make_lm
from src.utils.data_loader import auto_flatten_json_columns, build_dspy_examples
from src.dspy_components.signatures.signatures import create_copro_signature, MyPredictorModule
from src.dspy_components.optimizers.copro import copro_optimizer
from src.dspy_components.metrics.arabic_exact_match import arabic_exact_match
from src.dspy_components.metrics.dynamic_llm_judge import make_llm_judge_metric
from src.dspy_components.metrics.cosine_similarity import cosine_similarity

logger = logging.getLogger(__name__)

# Conditional import for GEPA (environment-dependent)
if settings.env != "Coder":
    from src.dspy_components.optimizers.gepa import gepa_optimizer
else:
    gepa_optimizer = copro_optimizer
    logger.info("Running in Coder environment, using COPRO as fallback for GEPA")

# Module-level state for DSPy configuration
_MPROC_SET = False
_config = {"configured": False, "model_key": None}


def ensure_spawn_once() -> None:
    """Ensure multiprocessing spawn method is set once."""
    global _MPROC_SET
    if not _MPROC_SET:
        multiprocessing.set_start_method("spawn", force=True)
        _MPROC_SET = True
        logger.debug("Multiprocessing spawn method set")


def configure_dspy_once(model_key: str) -> None:
    """
    Configure DSPy with the specified model (once per process).
    
    Args:
        model_key: The model key to use for DSPy
        
    Raises:
        RuntimeError: If DSPy is already configured with a different model
    """
    if _config["configured"]:
        if _config["model_key"] != model_key:
            raise RuntimeError(
                f"DSPy already configured with model '{_config['model_key']}'. "
                "Restart backend to switch."
            )
        return
    
    lm = make_lm(model_key)
    dspy.configure(lm=lm)
    _config.update({"configured": True, "model_key": model_key})
    logger.info(f"DSPy configured with model: {model_key}")


def _select_metric(metric_label: str, output_field_name: str):
    """
    Returns the evaluation metric function based on the label.
    
    Args:
        metric_label: The metric type label
        output_field_name: Name of the output field for LLM judge
        
    Returns:
        The metric function
    """
    label = (metric_label or "").strip().lower()
    
    if label == "exact match arabic":
        return arabic_exact_match
    elif label == "exact match english":
        return answer_exact_match
    elif label == "llm judge":
        return make_llm_judge_metric(output_field_name)
    elif label == "cosine similarity":
        return cosine_similarity
    else:
        logger.warning(f"Unknown metric label '{metric_label}', defaulting to exact match")
        return answer_exact_match


def _process_evaluation_results(results) -> Dict[str, list]:
    """
    Process evaluation results into correct/wrong example lists.
    
    Args:
        results: Evaluation results from DSPy
        
    Returns:
        Dictionary with correct and wrong example lists
    """
    example_results = []
    for example, prediction, score_val in results:
        example_results.append({
            "gold": dict(example),
            "pred": dict(prediction) if hasattr(prediction, 'items') else str(prediction),
            "correct": bool(score_val)
        })
    
    correct = [ex for ex in example_results if ex["correct"]]
    wrong = [ex for ex in example_results if not ex["correct"]]
    
    return {"correct": correct, "wrong": wrong}


def run_dspy_pipeline_sequential(
    req: Any,
    step: str = "baseline",
    baseline_score: Optional[float] = None
) -> Dict[str, Any]:
    """
    Runs baseline or optimized step based on 'step' flag.
    
    Args:
        req: The request object containing job parameters
        step: Either "baseline" or "optimize"
        baseline_score: The baseline score (required for optimize step)
        
    Returns:
        Dictionary with results for the specified step
    """
    # Extract request parameters
    llm_model_key = req.llm_model_key
    dataset_name = req.dataset_name
    dataset_ratio = req.dataset_ratio
    initial_instructions = req.initial_instructions
    signature_inputs = req.signature_inputs
    signature_outputs = req.signature_outputs
    column_mapping = req.column_mapping
    eval_metric_label = req.eval_metric_label
    num_threads = req.num_threads
    optimizer = req.optimizer
    teacher_lm_label = req.teacher_lm_label
    copro_breadth = req.copro_breadth
    copro_depth = req.copro_depth

    # Configure DSPy LLM (Student)
    configure_dspy_once(llm_model_key)
    ensure_spawn_once()

    # Load Langfuse dataset
    logger.info(f"Loading dataset: {dataset_name}")
    df = load_dataset(dataset_name)
    if df is None or getattr(df, "empty", False):
        raise ValueError(f"No data found for Langfuse dataset: {dataset_name}")
    flat_df = auto_flatten_json_columns(df)

    # Define the main signature
    copro_sig = create_copro_signature(initial_instructions, signature_inputs, signature_outputs)
    module = MyPredictorModule(signature=copro_sig)

    # Prepare training, testing examples
    examples = build_dspy_examples(flat_df, signature_inputs, signature_outputs, column_mapping)
    if not examples:
        raise ValueError("No training examples built. Check column mapping and dataset.")
    
    train_set, test_set = train_test_split(examples, test_size=dataset_ratio, random_state=22)
    logger.info(f"Dataset split: {len(train_set)} train, {len(test_set)} test")

    # Prepare the evaluation metric function
    output_field_name = signature_outputs[0]["name"]
    metric_fn = _select_metric(eval_metric_label, output_field_name)

    if step == "baseline":
        return _run_baseline(
            module=module,
            test_set=test_set,
            metric_fn=metric_fn,
            df=df,
            train_set=train_set,
            llm_model_key=llm_model_key,
            optimizer=optimizer
        )
    
    elif step == "optimize":
        return _run_optimization(
            req=req,
            module=module,
            train_set=train_set,
            test_set=test_set,
            metric_fn=metric_fn,
            output_field_name=output_field_name,
            optimizer=optimizer,
            teacher_lm_label=teacher_lm_label,
            copro_breadth=copro_breadth,
            copro_depth=copro_depth,
            num_threads=num_threads
        )
    
    else:
        raise ValueError(f"Unknown step: {step}")


def _run_baseline(
    module,
    test_set,
    metric_fn,
    df,
    train_set,
    llm_model_key: str,
    optimizer: str
) -> Dict[str, Any]:
    """Run the baseline evaluation step."""
    logger.info("Running baseline evaluation")
    
    evaluator = Evaluate(devset=test_set, num_threads=4, display_progress=True)
    score, results = evaluator(module, metric=metric_fn, return_outputs=True)
    
    logger.info(f"Baseline score: {float(score)}")
    
    processed = _process_evaluation_results(results)
    
    return {
        "baseline_score": float(score),
        "dataset_size": len(df),
        "train_size": len(train_set),
        "test_size": len(test_set),
        "model_used": llm_model_key,
        "optimizer": optimizer,
        "baseline_correct_examples": processed["correct"],
        "baseline_wrong_examples": processed["wrong"]
    }


def _run_optimization(
    req,
    module,
    train_set,
    test_set,
    metric_fn,
    output_field_name: str,
    optimizer: str,
    teacher_lm_label: str,
    copro_breadth: int,
    copro_depth: int,
    num_threads: int
) -> Dict[str, Any]:
    """Run the optimization step."""
    logger.info(f"Running optimization with {optimizer}")
    
    if optimizer == "GEPA":
        teacher_lm = make_lm(teacher_lm_label)
        compiled_module = gepa_optimizer(
            train_set=train_set,
            module=module,
            metric=metric_fn,
            auto=req.auto,
            reflection_minibatch_size=req.reflection_minibatch_size,
            num_threads=num_threads,
            teacher_lm=teacher_lm
        )
    else:  # COPRO
        compiled_module = copro_optimizer(
            train_set=train_set,
            module=module,
            metric=metric_fn,
            output_field=output_field_name,
            num_threads=num_threads,
            copro_breadth=copro_breadth,
            copro_depth=copro_depth
        )

    # Evaluate the compiled module
    logger.info("Evaluating optimized module")
    evaluator = Evaluate(devset=test_set, num_threads=4, display_progress=True)
    compiled_score, results = evaluator(compiled_module, metric=metric_fn, return_outputs=True)
    
    logger.info(f"Optimized score: {float(compiled_score)}")
    
    processed = _process_evaluation_results(results)
    optimized_instructions = compiled_module.predict.signature.instructions
    
    logger.info(f"Optimized instructions: {optimized_instructions}")

    if optimizer == "GEPA":
        return {
            "optimized_score": float(compiled_score),
            "optimized_instructions": optimized_instructions,
            "teacher_LLM": teacher_lm_label,
            "opt_correct_examples": processed["correct"],
            "opt_wrong_examples": processed["wrong"]
        }
    else:  # COPRO
        return {
            "optimized_score": float(compiled_score),
            "optimized_instructions": optimized_instructions,
            "copro_breadth": copro_breadth,
            "copro_depth": copro_depth,
            "opt_correct_examples": processed["correct"],
            "opt_wrong_examples": processed["wrong"]
        }
