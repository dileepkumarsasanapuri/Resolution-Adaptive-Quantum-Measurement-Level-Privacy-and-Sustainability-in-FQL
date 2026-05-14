import numpy as np

def estimate_leakage(measurements, noise_variance=None, clip=None):
    """
    Estimates Privacy Leakage using Entropy-Based Metric.
    
    Leakage = 1 - Normalized Entropy
    
    - High Confidence / Deterministic -> Low Entropy -> High Leakage (~1.0)
    - Random / Noisy -> High Entropy -> Low Leakage (~0.0)
    
    This works for both:
    - High Resolution (Probabilities)
    - Low Resolution (Binary Samples)
    - DP-Noised Outputs
    """
    if len(measurements) == 0:
        return 0.0
        
    # 1. Compute empirical probability from window
    # If inputs are probs, mean is the average prob.
    # If inputs are samples (0/1), mean is the empirical prob.
    # If inputs are Noised, mean is the empirical prob (noise cancels out).
    # FIX: Calculate Entropy PER SAMPLE, then average.
    # Do not average probabilities first (which destroys confidence info).
    
    measurements = np.array(measurements)
    
    # Clip probabilities
    p_clipped = np.clip(measurements, 1e-9, 1.0 - 1e-9)
    
    # Compute Entropy for EACH element
    # H(p) = -p*log(p) - (1-p)*log(1-p)
    entropies = -p_clipped * np.log2(p_clipped) - (1 - p_clipped) * np.log2(1 - p_clipped)
    
    # Average Entropy across the window
    avg_entropy = np.mean(entropies)
    
    # Leakage = 1 - AvgEntropy
    raw_leakage = 1.0 - avg_entropy
    
    return max(0.0, raw_leakage)
    
def estimate_leakage_scaled(measurements, resolution="high"):
    """
    Leakage = (1 - Entropy) * Capacity_Factor
    """
    base_leakage = estimate_leakage(measurements)
    
    factors = {
        "high": 1.0,
        "medium": 0.5,
        "low": 0.1
    }
    
    factor = factors.get(resolution, 1.0)
    return base_leakage * factor
