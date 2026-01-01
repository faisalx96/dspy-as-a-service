"""
Cosine similarity metric for evaluating semantic similarity between predictions and gold answers.
"""
import re
from typing import Optional, Any, Union
import dspy
from openai import OpenAI
from sentence_transformers import util

from src.config import settings

# Ambiguous reference patterns to penalize
AMBIGUOUS_PATTERNS = [
    r"\bhe\b", r"\bshe\b", r"\bit\b", r"\bthey\b", r"\bhis\b", r"\bher\b", r"\btheir\b",
    r"\bthem\b", r"\bthis\b", r"\bthat\b", r"\bthere\b", r"\bthese\b", r"\bthose\b",
    r"\bهو\b", r"\bهي\b",
    r"\bهم\b", r"\bهن\b", r"\bذلك\b", r"\bتلك\b", r"\bهذا\b", r"\bهذه\b"
]

# Initialize client using settings
_client: Optional[OpenAI] = None


def _get_embedding_client() -> OpenAI:
    """Get or create the embedding API client."""
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=settings.embedding_api_url,
            api_key=settings.embedding_api_key
        )
    return _client


def cosine_similarity(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Optional[Any] = None,
    pred_name: Optional[str] = None,
    pred_trace: Optional[Any] = None
) -> Union[dspy.Prediction, float]:
    """
    Measures semantic similarity between the predicted answer and ground truth.
    
    Args:
        gold: The gold example with expected answer
        pred: The prediction from the model
        trace: Optional trace for COPRO compatibility
        pred_name: Optional prediction name
        pred_trace: Optional prediction trace
        
    Returns:
        dspy.Prediction with score and feedback
    """
    gold_text = gold.answer.strip()
    pred_text = pred.answer.strip()
    
    if not pred_text:
        return dspy.Prediction(
            score=0.0,
            feedback="Prediction is empty. Rewrite clearly and explicitly."
        )
    
    client = _get_embedding_client()
    
    # Get embeddings
    gold_embed = client.embeddings.create(
        input=gold_text,
        model=settings.embedding_model
    ).data[0].embedding
    
    pred_embed = client.embeddings.create(
        input=pred_text,
        model=settings.embedding_model
    ).data[0].embedding
    
    score = float(util.cos_sim(gold_embed, pred_embed))
    
    # Apply penalty for ambiguous references
    penalty = 0.0
    for pattern in AMBIGUOUS_PATTERNS:
        if re.search(pattern, pred_text.lower()):
            penalty += 0.1
    
    score = max(0, score - penalty)
    
    # Build feedback
    feedback = f"Semantic Similarity: {score:.3f}."
    if penalty > 0:
        feedback += " Query may contain ambiguous references (e.g. vague pronouns). Clarify explicitly."
    if score < 0.75:
        feedback += " Rewrite the question so it is standalone and understandable without prior context."
    
    return dspy.Prediction(score=float(score), feedback=feedback)
