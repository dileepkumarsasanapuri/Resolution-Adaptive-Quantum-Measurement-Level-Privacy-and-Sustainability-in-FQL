def select_resolution(leakage, loss_delta, sensitive=True):
    """
    Rule-based adaptive controller.
    """
    # Tuned Thresholds based on comprehensive data (Baseline + RL + Rule)
    # Aggregated Stats: Mean ~0.15, Min ~0.045, Max ~0.60
    # 25th %ile ~0.07, 50th %ile ~0.10, 75th %ile ~0.15
    
    # New Dynamic Switching Logic (Robust across modes):
    # 1. High Leakage (> 0.12) -> LOW (Top ~40% risk, critical protection)
    # 2. Moderate Leakage (> 0.08) -> MEDIUM (Median risk, balanced)
    # 3. Low Leakage (<= 0.08) -> HIGH (Safe zone, prioritize learning)
    
    if sensitive:
        if leakage > 0.12:
            return "low"
        elif leakage > 0.08:
            return "medium"
        else:
            return "high"
    else:
        # Non-sensitive: maximize utility
        return "high"

import numpy as np
from collections import deque

class OnlineAdaptiveController:
    """
    Stateful controller that adapts to the specific dataset's leakage distribution.
    Uses Z-Score (Standard Score) to detect high-risk moments relative to the
    running history of the current training session.
    """
    def __init__(self, history_size=50):
        self.history = deque(maxlen=history_size)
        self.warmup_steps = 10
        
    def select_resolution(self, leakage, loss_delta, sensitive=True):
        self.history.append(leakage)
        
        if not sensitive:
            return "high"
            
        if len(self.history) < self.warmup_steps:
            # During warmup, be conservative but essentially gather data
            # Use safe default or fallback to absolute thresholds
            if leakage > 0.1: return "medium"
            return "high"
            
        # Compute Stats
        mean = np.mean(self.history)
        std = np.std(self.history) + 1e-9 # Avoid div/0
        
        # Calculate Z-Score: How many std devs above the mean is this leakage?
        z_score = (leakage - mean) / std
        
        # Dynamic Thresholds based on Relative Risk
        # Z > 1.0  => Top 16% risk (assuming normal) -> LOW
        # Z > 0.0  => Above Average risk -> MEDIUM
        # Z <= 0.0 => Below Average risk -> HIGH
        
        if z_score > 1.0:
            return "low"
        elif z_score > 0.0:
            return "medium"
        else:
            return "high"
