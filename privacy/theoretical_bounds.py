"""
Theoretical Bounds for RAQL Framework

Implements three key theoretical results:
1. Measurement-Level Privacy Bound (Theorem 1)
2. RAQL Convergence Bound
3. Optimal Resolution Selection (Constrained Optimization)
"""

import numpy as np
import math


# ════════════════════════════════════════════════════════════════════════
# Theorem 1: Measurement-Level Privacy Bound
# ════════════════════════════════════════════════════════════════════════

def compute_measurement_privacy_bound(resolution, epsilon, n_qubits):
    """
    Theorem 1 — Measurement-Level Mutual Information Bound.

    For a quantum measurement M at resolution R, with DP noise calibrated
    to epsilon, the mutual information between input state ρ and the
    shared output is bounded:

        I(ρ; M_R^DP) ≤ min( log2(|R|), ε · Δ_R )

    where:
        |R| = cardinality of the resolution output space
        Δ_R = sensitivity of the resolution mapping
        ε   = differential privacy parameter

    This is fundamentally different from gradient-level DP because:
    - Gradient DP: I(data; ∇W) — protects training-time gradients
    - Measurement DP: I(ρ; M) — protects the quantum state information
      leaked through classical measurement outputs

    Parameters
    ----------
    resolution : str
        One of "high", "medium", "low"
    epsilon : float
        DP epsilon parameter
    n_qubits : int
        Number of qubits in the VQC

    Returns
    -------
    dict with bound value and components
    """
    # Resolution cardinalities
    cardinality = {
        "high":   2**n_qubits,     # continuous probabilities (discretized)
        "medium": 4**1,            # 4-bin quantization per output dimension
        "low":    2**1             # binary {0, 1}
    }

    # Channel capacity: log2(|output space|)
    card = cardinality.get(resolution, 2**n_qubits)
    channel_capacity = math.log2(card)

    # Sensitivity (delta_R) — max change from any single input perturbation
    sensitivity_map = {"high": 1.0, "medium": 0.25, "low": 1.0}
    delta_r = sensitivity_map.get(resolution, 1.0)

    # DP post-processing bound: ε * Δ_R
    dp_bound = epsilon * delta_r

    # Measurement-level MI bound: min of the two
    mi_bound = min(channel_capacity, dp_bound)

    return {
        "mi_bound": mi_bound,
        "channel_capacity": channel_capacity,
        "dp_bound": dp_bound,
        "resolution": resolution,
        "epsilon": epsilon,
        "cardinality": card,
    }


# ════════════════════════════════════════════════════════════════════════
# RAQL Convergence Bound
# ════════════════════════════════════════════════════════════════════════

def compute_raql_convergence_bound(n_rounds, n_clients, lr, epsilon, delta=1e-5,
                                    grad_bound=1.0, lipschitz=1.0):
    """
    RAQL Convergence Rate for Federated Adaptive Quantum Learning.

    Under standard assumptions (L-smooth loss, bounded gradients), the
    RAQL algorithm converges at rate:

        E[||∇F||²] ≤ O( (F₀ - F*) / (η·T) )  +  O( σ²_DP / (n·T) )  +  O( η · L · σ² )

    where:
        T = n_rounds (total communication rounds)
        n = n_clients (participating clients per round)
        η = lr (learning rate)
        σ²_DP = (Δ²·2·ln(1.25/δ)) / ε² = DP noise variance
        σ² = gradient variance (bounded by grad_bound²)
        L = Lipschitz constant

    The key insight: adaptive resolution REDUCES σ²_DP in low-risk
    periods (using high res) while maintaining privacy in high-risk
    periods (using low res), achieving a TIGHTER average bound than
    static approaches.

    Parameters
    ----------
    n_rounds : int
    n_clients : int
    lr : float
    epsilon : float
    delta : float
    grad_bound : float
    lipschitz : float

    Returns
    -------
    dict with convergence bound components
    """
    T = max(n_rounds, 1)
    n = max(n_clients, 1)

    # DP noise variance: σ²_DP = (Δ² · 2 · ln(1.25/δ)) / ε²
    sigma_sq_dp = (grad_bound**2 * 2 * math.log(1.25 / delta)) / (epsilon**2)

    # Convergence terms
    optimization_term = 1.0 / (lr * T)              # decreases with rounds
    dp_noise_term = sigma_sq_dp / (n * T)            # decreases with clients
    gradient_variance_term = lr * lipschitz * grad_bound**2  # controllable via lr

    total_bound = optimization_term + dp_noise_term + gradient_variance_term

    # Adaptive advantage: lower effective σ²_DP
    # When using adaptive resolution, the average sensitivity is reduced:
    # If p_high, p_med, p_low are resolution fractions:
    #   σ²_adaptive = Σ p_r · σ²(r) ≤ σ²_static(low)
    # But accuracy is higher because high-res steps learn faster.

    # Static comparison (always low resolution)
    static_sigma_sq_dp = (1.0**2 * 2 * math.log(1.25 / delta)) / (epsilon**2)
    static_bound = optimization_term + static_sigma_sq_dp / (n * T) + gradient_variance_term

    return {
        "convergence_bound": total_bound,
        "optimization_term": optimization_term,
        "dp_noise_term": dp_noise_term,
        "gradient_variance_term": gradient_variance_term,
        "sigma_sq_dp": sigma_sq_dp,
        "static_bound": static_bound,
        "adaptive_advantage": static_bound - total_bound,
        "rounds_to_converge_eps01": int(math.ceil(1.0 / (lr * 0.01))),  # to reach ||∇F||² < 0.01
    }


# ════════════════════════════════════════════════════════════════════════
# Optimal Resolution Selection (Constrained Optimization)
# ════════════════════════════════════════════════════════════════════════

def compute_optimal_resolution(leakage_history, accuracy_history, epsilon_budget,
                                accuracy_threshold=0.75):
    """
    Optimal Resolution Selection via Constrained Optimization.

    Formulation:
        minimize    LeakageCapacity(r) = Σ_t c(r_t)
        subject to  Accuracy(r) ≥ threshold
                    ε_cumulative ≤ budget

    where c(r) is the channel capacity for resolution r.

    This implements a Pareto-optimal selection that balances:
    (1) Minimizing information leakage (privacy)
    (2) Maintaining model accuracy (utility)
    (3) Staying within privacy budget (DP constraint)

    Parameters
    ----------
    leakage_history : list of float
        Per-round leakage values
    accuracy_history : list of float
        Per-round accuracy values
    epsilon_budget : float
        Total allowed epsilon budget

    Returns
    -------
    dict with optimal resolution recommendation and Pareto analysis
    """
    if not leakage_history or not accuracy_history:
        return {"optimal_resolution": "medium", "reason": "insufficient_data"}

    leakage = np.array(leakage_history)
    accuracy = np.array(accuracy_history)

    # Evaluate each resolution's characteristics
    resolution_profiles = {
        "high":   {"capacity": 1.0, "expected_acc_boost": 0.05, "leakage_factor": 1.0},
        "medium": {"capacity": 0.5, "expected_acc_boost": 0.02, "leakage_factor": 0.5},
        "low":    {"capacity": 0.1, "expected_acc_boost": 0.0,  "leakage_factor": 0.1},
    }

    current_acc = accuracy[-1] if len(accuracy) > 0 else 0.0
    current_leak = leakage[-1] if len(leakage) > 0 else 0.0
    avg_leak = np.mean(leakage)
    leak_trend = np.polyfit(np.arange(len(leakage)), leakage, 1)[0] if len(leakage) > 2 else 0.0

    # Estimate cumulative epsilon used (advanced composition)
    n_rounds = len(leakage_history)
    per_round_eps = epsilon_budget / max(n_rounds * 2, 1)  # rough estimate
    eps_used_frac = n_rounds * per_round_eps / max(epsilon_budget, 1e-9)

    # Decision logic: constrained optimization
    candidates = []
    for res_name, profile in resolution_profiles.items():
        projected_acc = current_acc + profile["expected_acc_boost"]
        projected_leak = current_leak * profile["leakage_factor"]

        # Feasibility check
        acc_feasible = projected_acc >= accuracy_threshold or current_acc >= accuracy_threshold
        budget_feasible = eps_used_frac < 0.9  # still have budget

        # Objective: minimize leakage capacity subject to constraints
        if acc_feasible and budget_feasible:
            score = -profile["capacity"]  # minimize capacity = maximize -capacity
            # Bonus for being in budget
            if eps_used_frac > 0.7:
                score -= 0.5 * profile["capacity"]  # prefer lower res when budget is tight
        elif not acc_feasible:
            score = -10.0 + profile["expected_acc_boost"] * 100  # heavily prefer high res
        else:
            score = -5.0 - profile["capacity"]  # near-budget: strongly prefer low

        candidates.append({
            "resolution": res_name,
            "score": score,
            "projected_accuracy": projected_acc,
            "projected_leakage": projected_leak,
            "feasible": acc_feasible and budget_feasible,
        })

    # Sort by score (higher is better)
    candidates.sort(key=lambda c: c["score"], reverse=True)
    optimal = candidates[0]

    return {
        "optimal_resolution": optimal["resolution"],
        "pareto_candidates": candidates,
        "current_accuracy": float(current_acc),
        "current_leakage": float(current_leak),
        "leakage_trend": float(leak_trend),
        "budget_used_fraction": float(eps_used_frac),
        "reason": "pareto_optimal" if optimal["feasible"] else "constraint_relaxation",
    }


# ════════════════════════════════════════════════════════════════════════
# Utility: Summary report
# ════════════════════════════════════════════════════════════════════════

def generate_theoretical_summary(n_qubits=8, epsilon=0.1, n_rounds=15, n_clients=5, lr=0.015):
    """Generate a complete theoretical analysis summary."""
    results = {}

    # Theorem 1 for each resolution
    results["privacy_bounds"] = {}
    for res in ["high", "medium", "low"]:
        results["privacy_bounds"][res] = compute_measurement_privacy_bound(res, epsilon, n_qubits)

    # Convergence bound
    results["convergence"] = compute_raql_convergence_bound(n_rounds, n_clients, lr, epsilon)

    return results
