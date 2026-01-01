"""
LLM Judge metric for evaluating model predictions using an LLM as the judge.
"""
from typing import Callable, Optional, Union

import dspy


class AnswerJudge(dspy.Signature):
    """
    LLM Judge signature for evaluating answer correctness.
    
    Given the reference (gold) answer and the candidate answer produced by a model,
    output 'yes' if the candidate is semantically correct and complete (same intent);
    otherwise 'no'.
    """
    judge_instruction: str = dspy.InputField(desc="Grading criterion")
    reference_answer: str = dspy.InputField(desc="Ground-truth answer")
    candidate_answer: str = dspy.InputField(desc="Model-generated answer")
    judgment: str = dspy.OutputField(desc="'yes' or 'no'")


def llm_judge_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    output_field: str,
    trace: Optional[bool] = None
) -> Union[float, bool]:
    """
    Returns 1.0 if the judge LM says the candidate answer is correct, else 0.0.
    Inside COPRO's training loop (trace is not None) it may return a bool,
    which DSPy treats the same.
    
    Args:
        gold: The gold example with expected answer
        pred: The prediction from the model
        output_field: The name of the output field to compare
        trace: Optional trace for COPRO compatibility
        
    Returns:
        Score (float) or correctness (bool) depending on context
    """
    eval_question = (
        "Does the CANDIDATE_ANSWER express the **same intent and cover all the "
        "essential information** as the REFERENCE_ANSWER? "
        "Reply ONLY with 'yes' or 'no'. "
        "If you are uncertain, reply 'no'."
    )
    
    judge = dspy.Predict(AnswerJudge)
    result = judge(
        judge_instruction=eval_question,
        reference_answer=getattr(gold, output_field, ""),
        candidate_answer=getattr(pred, output_field, ""),
    )
    
    is_correct = str(result.judgment).strip().lower().startswith("y")
    
    # COPRO training step -> a boolean is fine
    if trace is not None:
        return is_correct
    
    # Regular evaluation -> return a numeric score
    return 1.0 if is_correct else 0.0


def make_llm_judge_metric(output_field_name: str) -> Callable:
    """
    Create a metric function with the output field injected.
    
    Args:
        output_field_name: The name of the field to use for comparison
        
    Returns:
        A metric function compatible with DSPy evaluators
    """
    def metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Optional[bool] = None
    ) -> Union[float, bool]:
        return llm_judge_metric(gold, pred, output_field_name, trace)
    
    return metric
