"""
Dynamic signature creation for DSPy modules.
"""
import uuid
from typing import Any, Dict, List, Type

import dspy


def create_copro_signature(
    initial_instructions: str,
    inputs: List[Dict[str, str]],
    outputs: List[Dict[str, str]]
) -> Type[dspy.Signature]:
    """
    Dynamically creates a DSPy signature class from user-defined inputs, outputs and instructions.

    Args:
        initial_instructions: General task instructions or prompt to describe the model's objective
        inputs: List of input field dicts, each containing {"name": str, "desc": str}
        outputs: List of output field dicts, each containing {"name": str, "desc": str}

    Returns:
        A runtime-generated subclass of dspy.Signature
    """
    # Dict to hold class attributes
    attributes: Dict[str, Any] = {
        "__doc__": initial_instructions or "Automatically generated signature."
    }

    # Add input fields
    for field in inputs:
        name = field.get("name")
        if name:
            desc = field.get("desc", f"Input field: {name}")
            attributes[name] = dspy.InputField(desc=desc)

    # Add output fields
    for field in outputs:
        name = field.get("name")
        if name:
            desc = field.get("desc", f"Output field: {name}")
            attributes[name] = dspy.OutputField(desc=desc)

    # Create a unique signature name
    signature_name = f"UserSignature_{uuid.uuid4().hex[:8]}"
    
    DynamicSignature = type(signature_name, (dspy.Signature,), attributes)
    
    return DynamicSignature


class MyPredictorModule(dspy.Module):
    """
    A simple predictor module that wraps a dynamic signature.
    """
    
    def __init__(self, signature: Type[dspy.Signature]):
        """
        Initialize the predictor module with a dynamic signature.
        
        Args:
            signature: The DSPy signature class to use for predictions
        """
        super().__init__()
        self.signature = signature
        self.predict = dspy.Predict(self.signature)

    def forward(self, **kwargs: Any) -> dspy.Prediction:
        """
        Forward pass through the predictor.
        
        Args:
            **kwargs: Input fields matching the signature
            
        Returns:
            The prediction result
        """
        prediction = self.predict(**kwargs)
        return prediction
