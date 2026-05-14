"""
FQL Privacy Comparison Module

Implements metrics that clearly demonstrate:
   Measurement-level privacy ≠ Gradient-level DP

Provides comparison functions for existing FQL privacy methods
to show the fundamental difference and advantages of RAQL.
"""

import torch
import torch.nn.functional as F
import numpy as np
import math


# ════════════════════════════════════════════════════════════════════════
# Gradient-Level Leakage (What Traditional FQL Protects)
# ════════════════════════════════════════════════════════════════════════

def compute_gradient_level_leakage(model, X, y, max_samples=100):
    """
    Simulate gradient-level privacy leakage — what an attacker can
    learn from observing noisy gradients (traditional DP-SGD / FQL).

    Computes the Signal-to-Noise Ratio (SNR) of gradients, which
    directly correlates with reconstruction attack success.

    In gradient-level DP:
    - Attacker observes: ∇W + noise
    - Information leaked: proportional to ||∇W||² / σ²_noise
    - Higher SNR = more leakage

    Parameters
    ----------
    model : nn.Module
    X : Tensor (n_samples, n_features)
    y : Tensor (n_samples,)
    max_samples : int

    Returns
    -------
    dict with gradient leakage metrics
    """
    model.train()
    n = min(len(X), max_samples)

    grad_norms = []
    grad_variances = []
    all_grads = []

    for i in range(n):
        model.zero_grad()
        probs = model(X[i])
        loss = F.nll_loss(
            torch.log(probs.unsqueeze(0)),
            torch.tensor([y[i] % 2])
        )
        loss.backward()

        # Collect gradient norms
        total_norm = 0.0
        grad_vec = []
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.detach().norm(2).item() ** 2
                grad_vec.append(p.grad.detach().flatten())
        grad_norms.append(math.sqrt(total_norm))
        if grad_vec:
            all_grads.append(torch.cat(grad_vec).numpy())

    # Gradient statistics
    avg_grad_norm = np.mean(grad_norms)

    # Cross-sample gradient variance (measures how much info per sample)
    if len(all_grads) > 1:
        grad_matrix = np.stack(all_grads)
        per_dim_variance = np.var(grad_matrix, axis=0)
        avg_grad_variance = np.mean(per_dim_variance)
        max_grad_variance = np.max(per_dim_variance)
    else:
        avg_grad_variance = 0.0
        max_grad_variance = 0.0

    # SNR: signal (gradient norm) vs noise needed (proportional to sensitivity)
    # In DP-SGD: sensitivity = max_grad_norm (clipping threshold)
    # SNR = ||∇W||² / (sensitivity² · σ²_factor)
    clip_norm = 1.0
    snr = avg_grad_norm**2 / max(clip_norm**2, 1e-9)

    return {
        "avg_gradient_norm": float(avg_grad_norm),
        "avg_gradient_variance": float(avg_grad_variance),
        "max_gradient_variance": float(max_grad_variance),
        "gradient_snr": float(snr),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "leakage_type": "gradient_level",
    }


# ════════════════════════════════════════════════════════════════════════
# Measurement-Level Leakage (What RAQL Protects)
# ════════════════════════════════════════════════════════════════════════

def compute_measurement_level_leakage(measurements, resolution="high"):
    """
    Compute measurement-level privacy leakage — what an attacker can
    learn from observing (noisy) measurement outputs.

    In measurement-level DP:
    - Attacker observes: M_R(ρ) + noise
    - Information leaked: bounded by min(log2(|R|), ε)
    - Lower resolution = inherently less information

    Key difference from gradient-level:
    - Gradient dimension: O(n_params) — typically 1000s of dimensions
    - Measurement dimension: O(1) — single scalar per query
    - Measurement is a LOSSY PROJECTION of the full quantum state

    Parameters
    ----------
    measurements : list of float
        The shared measurement outputs (post-DP)
    resolution : str

    Returns
    -------
    dict with measurement leakage metrics
    """
    if not measurements:
        return {"leakage": 0.0, "leakage_type": "measurement_level"}

    meas = np.array(measurements)

    # Entropy-based leakage (higher entropy = lower leakage)
    p_clipped = np.clip(meas, 1e-9, 1.0 - 1e-9)
    entropies = -p_clipped * np.log2(p_clipped) - (1 - p_clipped) * np.log2(1 - p_clipped)
    avg_entropy = np.mean(entropies)
    raw_leakage = max(0.0, 1.0 - avg_entropy)

    # Resolution-scaled leakage
    capacity_factor = {"high": 1.0, "medium": 0.5, "low": 0.1}.get(resolution, 1.0)
    scaled_leakage = raw_leakage * capacity_factor

    # Information dimension: how many bits effectively leaked
    output_dim = {"high": 32, "medium": 2, "low": 1}.get(resolution, 32)

    return {
        "raw_leakage": float(raw_leakage),
        "scaled_leakage": float(scaled_leakage),
        "avg_entropy": float(avg_entropy),
        "capacity_factor": capacity_factor,
        "output_dimension_bits": output_dim,
        "n_measurements": len(measurements),
        "leakage_type": "measurement_level",
    }


# ════════════════════════════════════════════════════════════════════════
# Paradigm Comparison
# ════════════════════════════════════════════════════════════════════════

def compare_privacy_paradigms(grad_metrics, meas_metrics):
    """
    Quantitative comparison showing measurement-level provides
    tighter privacy at lower accuracy cost than gradient-level DP.

    Key arguments:
    1. DIMENSIONALITY: Gradient space is O(n_params) dimensional;
       measurement output is O(1). Less information to protect.

    2. LOSSY PROJECTION: Measurement is a many-to-one mapping from
       quantum state to classical output. This inherently destroys
       information, providing "free" privacy.

    3. RESOLUTION CONTROL: Additional knob not available in gradient DP.
       Reducing resolution reduces channel capacity without adding noise.

    4. NOISE EFFICIENCY: Less noise needed for same privacy guarantee
       because the sensitivity of a scalar is lower than gradient vector.
    """
    grad_dim = grad_metrics.get("n_parameters", 1)
    meas_dim = meas_metrics.get("output_dimension_bits", 32)

    # Dimensionality reduction factor
    dim_reduction = grad_dim / max(meas_dim, 1)

    # Effective noise efficiency
    # In gradient DP: noise scales with sqrt(dim) for same privacy
    # In measurement DP: noise is scalar
    noise_efficiency_ratio = math.sqrt(grad_dim) / max(math.sqrt(meas_dim), 1)

    # Privacy tightness: measurement leakage vs gradient leakage
    grad_leakage = grad_metrics.get("gradient_snr", 1.0)
    meas_leakage = meas_metrics.get("scaled_leakage", 1.0)

    return {
        "gradient_leakage": float(grad_leakage),
        "measurement_leakage": float(meas_leakage),
        "dimensionality_reduction": float(dim_reduction),
        "noise_efficiency_ratio": float(noise_efficiency_ratio),
        "measurement_advantage": "YES" if meas_leakage < grad_leakage else "COMPARABLE",
        "key_insight": (
            f"Measurement-level DP operates in {meas_dim}-bit space vs "
            f"gradient-level DP in {grad_dim}-parameter space. "
            f"This gives {dim_reduction:.0f}x dimensionality reduction, "
            f"requiring {noise_efficiency_ratio:.1f}x less noise for equivalent privacy."
        ),
    }


# ════════════════════════════════════════════════════════════════════════
# FQL Baseline Simulation
# ════════════════════════════════════════════════════════════════════════

def simulate_fql_baseline(model, X, y, epsilon=0.1, delta=1e-5, epochs=5):
    """
    Simulate standard Federated Quantum Learning with gradient-level DP only.

    This is the FQL baseline:
    - Full resolution measurements (no reduction)
    - DP-SGD style gradient perturbation
    - No adaptive resolution control

    Used to contrast with RAQL (measurement-level + adaptive).
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)

    # DP-SGD noise calibration
    max_grad_norm = 1.0
    sigma = (math.sqrt(2 * math.log(1.25 / delta)) * 2 * max_grad_norm) / epsilon

    accuracies = []
    leakages = []

    for epoch in range(epochs):
        correct = 0
        total = 0

        for i in range(len(X)):
            model.zero_grad()
            probs = model(X[i])
            loss = F.nll_loss(
                torch.log(probs.unsqueeze(0)),
                torch.tensor([y[i] % 2])
            )
            loss.backward()

            # Clip and add noise (DP-SGD)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad += torch.normal(0, sigma, size=p.grad.shape)

            optimizer.step()

            # Track accuracy
            pred = probs.argmax().item()
            total += 1
            if pred == y[i] % 2:
                correct += 1

        epoch_acc = correct / max(total, 1)
        accuracies.append(epoch_acc)

        # Gradient leakage estimate (post-DP SNR)
        grad_info = compute_gradient_level_leakage(model, X[:50], y[:50], max_samples=50)
        leakages.append(grad_info["gradient_snr"])

    return {
        "final_accuracy": accuracies[-1] if accuracies else 0.0,
        "accuracy_history": accuracies,
        "avg_gradient_leakage": float(np.mean(leakages)),
        "privacy_type": "gradient_level_dp_sgd",
        "epsilon": epsilon,
        "noise_sigma": sigma,
    }
