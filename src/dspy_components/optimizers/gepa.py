"""
GEPA optimizer wrapper for DSPy prompt optimization.
"""
import logging
from typing import Callable, Optional

import dspy
from dspy import Example, Module, GEPA

logger = logging.getLogger(__name__)


def gepa_optimizer(
    train_set: list[Example],
    module: Module,
    metric: Callable,
    auto: str,
    reflection_minibatch_size: int,
    num_threads: int,
    teacher_lm: Optional[dspy.LM] = None
) -> Module:
    """
    Optimize a DSPy module using the GEPA optimizer.

    Args:
        train_set: List of training examples
        module: The DSPy module to optimize
        metric: The evaluation metric function
        auto: Optimization budget ("light", "medium", "heavy")
        reflection_minibatch_size: Size of minibatch for reflection
        num_threads: Number of threads for parallel evaluation
        teacher_lm: Optional teacher language model for reflection

    Returns:
        The compiled/optimized module
    """
    logger.info(
        f"Starting GEPA optimization (auto={auto}, "
        f"reflection_minibatch_size={reflection_minibatch_size}, threads={num_threads})"
    )
    
    optimizer = GEPA(
        metric=metric,
        auto=auto,
        num_threads=num_threads,
        track_stats=True,
        reflection_minibatch_size=reflection_minibatch_size,
        reflection_lm=teacher_lm
    )
    
    optimized_module = optimizer.compile(
        module,
        trainset=train_set,
    )
    
    logger.info("GEPA optimization completed")
    return optimized_module
