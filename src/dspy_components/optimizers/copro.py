"""
COPRO optimizer wrapper for DSPy prompt optimization.
"""
import logging
from typing import Callable

from dspy import Example, Module
from dspy.teleprompt import COPRO

logger = logging.getLogger(__name__)


def copro_optimizer(
    train_set: list[Example],
    module: Module,
    metric: Callable,
    output_field: str,
    num_threads: int,
    copro_breadth: int,
    copro_depth: int
) -> Module:
    """
    Optimize a DSPy module using the COPRO optimizer.

    Args:
        train_set: List of training examples
        module: The DSPy module to optimize
        metric: The evaluation metric function
        output_field: Name of the output field
        num_threads: Number of threads for parallel evaluation
        copro_breadth: Number of instruction candidates per iteration
        copro_depth: Number of optimization rounds

    Returns:
        The compiled/optimized module
    """
    logger.info(
        f"Starting COPRO optimization (breadth={copro_breadth}, depth={copro_depth}, "
        f"threads={num_threads})"
    )
    
    optimizer = COPRO(metric=metric, breadth=copro_breadth, depth=copro_depth)
    
    eval_kwargs = dict(
        num_threads=num_threads,
        display_progress=True,
        display_table=0
    )
    
    compiled_module = optimizer.compile(
        module,
        trainset=train_set,
        eval_kwargs=eval_kwargs
    )
    
    logger.info("COPRO optimization completed")
    return compiled_module
