import torch

def high_resolution(probs):
    # Full probability (max leakage)
    return probs.detach().clone()

def medium_resolution(probs, bins=4):
    # Quantized probability
    return torch.round(probs * bins) / bins

def low_resolution(probs, threshold=0.5):
    # Binary measurement
    return (probs > threshold).float()
