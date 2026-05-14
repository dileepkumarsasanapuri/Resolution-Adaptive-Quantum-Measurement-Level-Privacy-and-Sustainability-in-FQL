import torch
import numpy as np
from quantum.measurement import (
    high_resolution,
    medium_resolution,
    low_resolution
)
from privacy.dp_mechanism import DPMechanism
from privacy.sensitivity import resolution_sensitivity

def inference_local_private_vqc(
    model,
    X,
    mode="baseline",
    epsilon=0.5,
    delta=1e-5,
    resolution="high" # Default for baseline
):
    """
    Runs inference on X with the specified privacy mode.
    Returns the noisy measurements.
    """
    model.eval()
    measurements = []
    
    # Determine resolution strategy based on mode (simplified for inference)
    # For Adaptive modes, we simulate a representative policy or use the 'average' behavior?
    # Better: Use the same logic as training but without backprop.
    # However, Adaptive controller depends on 'leakage' history. 
    # For single-pass inference, we might just default to 'medium' for adaptive 
    # or let it adapt (start fresh).
    # Since we want to compare Member vs Non-Member, and Members were trained with 
    # evolving resolution, Non-Members should be evaluated similarly.
    # But usually, Non-Members are "Test Queries". 
    # Let's align with `train_client` defaults.
    
    current_resolution = resolution
    if mode == "baseline":
        current_resolution = "high"
    elif mode == "static":
        current_resolution = "low"
    elif mode.startswith("adaptive"):
        current_resolution = "medium" # Start/Default for adaptive

    with torch.no_grad():
        for i in range(len(X)):
            probs = model(X[i])  # Defined FIRST

            # ---- OUTPUT SMOOTHING & CLIPPING (Defense Match) ----
            temperature = 5.0
            probs = probs ** (1.0 / temperature)
            probs = probs / probs.sum()

            max_conf = 0.9
            if probs.max() > max_conf:
                probs = torch.clamp(probs, max=max_conf)
                probs = probs / probs.sum()
            if current_resolution == "high":
                reduced = high_resolution(probs)[0].item()
            elif current_resolution == "medium":
                reduced = medium_resolution(probs)[0].item()
            else:
                reduced = low_resolution(probs)[0].item()
            
            # 2. Differential Privacy
            if mode == "baseline":
                # No noise
                measurements.append(reduced)
            else:
                sensitivity = resolution_sensitivity(current_resolution)
                dp = DPMechanism(epsilon, delta, sensitivity)
                measurements.append(dp.apply(reduced))
                
            # Note: We don't update resolution during inference for simplicity 
            # and because inference is usually stateless in this context.
            
    return measurements
