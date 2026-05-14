import numpy as np

class DPMechanism:
    """
    Differential Privacy mechanism applied to
    quantum measurement outputs.
    """

    def __init__(self, epsilon, delta, sensitivity):
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity

    def gaussian_noise(self):
        sigma = (self.sensitivity * np.sqrt(2 * np.log(1.25 / self.delta))) / self.epsilon
        return np.random.normal(0, sigma)

    def apply(self, measurement):
        """
        Apply DP noise to a measurement scalar.
        """
        noise = self.gaussian_noise()
        return measurement + noise

class DPAccountant:
    """
    Tracks cumulative privacy budget usage.
    Supports Basic and Advanced Composition.
    """
    def __init__(self):
        self.history = [] # List of (epsilon, delta) tuples
        
    def step(self, epsilon, delta):
        self.history.append((epsilon, delta))
        
    def get_budget(self, method="advanced"):
        if not self.history:
            return {"epsilon": 0.0, "delta": 0.0}

        # 1. Total Delta (Simple Sum approximation for loose bound)
        # Delta accumulates linearly approximately
        total_delta = sum(h[1] for h in self.history)
        
        # 2. Total Epsilon
        eps_vec = np.array([h[0] for h in self.history])
        
        if method == "basic":
            # Composition Thm 1: Sum of Epsilon
            total_eps = np.sum(eps_vec)
            
        elif method == "advanced":
            # Advanced Composition Theorem (Dwork et al.)
            # For k mechanisms each with (eps, delta):
            # Total Eps = eps * sqrt(2k ln(1/delta')) + k*eps(e^eps - 1)
            # We assume homogeneous steps for simplicity:
            # If heterogeneous, use weighted sum variance approach.
            
            # Simplified generic approximate bound:
            # Eps_global ~= Sqrt(Sum(eps_i^2) * 2 * ln(1/delta_target)) + 0.5 * Sum(eps_i^2)
            # Let's use a target delta for the composition analysis, e.g., 1e-5
            delta_target = 1e-5
            
            sum_sq_eps = np.sum(eps_vec**2)
            term1 = np.sqrt(sum_sq_eps * 2 * np.log(1/delta_target))
            term2 = 0.5 * sum_sq_eps
            total_eps = term1 + term2
            
            # Delta also increases, usually we fix delta_target and solve for Eps.
            total_delta = delta_target + sum(h[1] for h in self.history) # Input deltas add up

        return {
            "epsilon": float(total_eps),
            "delta": float(total_delta),
            "steps": len(self.history)
        }
    
    def reset(self):
        self.history = []


def compute_measurement_mi_bound(resolution, epsilon, n_qubits=8):
    """
    Mutual Information bound for measurement outputs.

    I(ρ; M_R^DP) ≤ min(log2(|R|), ε · Δ_R)

    This is fundamentally tighter than gradient-level MI bounds
    because measurement output is a scalar (1 dimension) vs
    gradient space (n_params dimensions).
    """
    import math

    cardinality = {"high": 2**n_qubits, "medium": 4, "low": 2}
    card = cardinality.get(resolution, 2**n_qubits)
    channel_cap = math.log2(card)

    sensitivity = {"high": 1.0, "medium": 0.25, "low": 1.0}
    delta_r = sensitivity.get(resolution, 1.0)

    dp_bound = epsilon * delta_r
    return min(channel_cap, dp_bound)


def get_effective_epsilon(resolution, base_epsilon):
    """
    Resolution-dependent effective privacy parameter.

    Lower resolution inherently reduces the amount of information
    in the output channel, providing an amplified privacy guarantee:

    ε_eff(R) = base_ε × capacity_factor(R)

    For low resolution: ε_eff = 0.1 × base_ε (10x amplification)
    """
    capacity_factor = {"high": 1.0, "medium": 0.5, "low": 0.1}
    factor = capacity_factor.get(resolution, 1.0)
    return base_epsilon * factor
