"""
Arabic exact match metric for evaluating exact string matches.
"""
from typing import Any, Optional, Union
import dspy


def arabic_exact_match(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Optional[Any] = None,
    pred_name: Optional[str] = None,
    pred_trace: Optional[Any] = None
) -> Union[float, dspy.Prediction]:
    """
    Exact match evaluation that works with both COPRO and GEPA.
    
    Args:
        gold: The gold example with expected answer
        pred: The prediction from the model
        trace: Optional trace for COPRO compatibility
        pred_name: Optional prediction name for GEPA
        pred_trace: Optional prediction trace for GEPA
        
    Returns:
        Score (float) for plain evaluation, or Prediction with feedback for GEPA
    """
    gold_ans = str(gold.answer)
    pred_ans = str(pred.answer)
    
    score = 1.0 if gold_ans == pred_ans else 0.0
    
    # Mode 1: Plain evaluation, COPRO - return score only
    if trace is None and pred_name is None and pred_trace is None:
        return score
    
    # Mode 2: GEPA reflection - return Prediction with feedback
    if score == 1.0:
        feedback = "Exact match"
    else:
        feedback = (
            f"Mismatch.\n"
            f"Expected (gold): {gold_ans}\n"
            f"Got (pred):      {pred_ans}\n"
            f"Output must be an exact match to the gold answer."
        )
    
    return dspy.Prediction(score=float(score), feedback=feedback)
