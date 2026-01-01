"""
DSPy optimizers for prompt engineering.
"""
from src.dspy_components.optimizers.copro import copro_optimizer

__all__ = ["copro_optimizer"]

# GEPA is conditionally available
try:
    from src.dspy_components.optimizers.gepa import gepa_optimizer
    __all__.append("gepa_optimizer")
except ImportError:
    pass

