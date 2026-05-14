from quantum.train_local import train_local_vqc, train_dp_sgd_vqc
from quantum.train_local_private import train_local_private_vqc
from privacy.dp_accountant import DPAccountant
import numpy as np

# Global DP accountant (tracks all rounds & clients)
accountant = DPAccountant()


def train_client(
    model,
    X,
    y,
    mode="baseline",
    client_id=None,
    epsilon=0.5,
    delta=1e-5,
    lambda_penalty=1.0,
    epochs=5,
    rl_agent=None
):
    """
    Trains a client model under different privacy modes.
    """

    # -------- BASELINE (NO PRIVACY) --------
    if mode == "baseline":
        leakage = train_local_vqc(model, X, y, epochs=epochs)
        # Baseline has max cost (High Res assumed)
        # Energy=1.0, Comm=1.0 per step
        from privacy.leakage_estimator import estimate_leakage_scaled
        
        epochs = epochs # default in train_local_vqc
        steps = len(X) * epochs
        metrics = {
            "measurements": leakage,
            "energy": 1.0 * steps,
            "comm": 1.0 * steps,
            "resolutions": ["high"] * steps,
            "privacy_leakage": estimate_leakage_scaled(leakage, resolution="high")
        }
        return model, metrics

    # -------- DP-SGD (GRADIENT PERTURBATION) --------
    elif mode == "dp_sgd":
        leakage = train_dp_sgd_vqc(model, X, y, epochs=epochs, epsilon=epsilon, delta=delta)
        # Same cost as baseline computationally, but adds gradient noise
        from privacy.leakage_estimator import estimate_leakage_scaled
        steps = len(X) * epochs
        metrics = {
            "measurements": leakage,
            "energy": 1.0 * steps,
            "comm": 1.0 * steps,
            "resolutions": ["high"] * steps,
            "privacy_leakage": estimate_leakage_scaled(leakage, resolution="high")
        }
        return model, metrics

    # -------- STATIC PRIVACY (ALWAYS LOW RESOLUTION) --------
    elif mode == "static":
        resolution = "low"

        model, metrics = train_local_private_vqc(
            model,
            X,
            y,
            resolution=resolution,
            epsilon=epsilon,
            delta=delta,
            lambda_penalty=lambda_penalty,
            epochs=epochs
        )
        return model, metrics

    # -------- ADAPTIVE PRIVACY (RULE-BASED FOR NOW) --------
    elif mode == "adaptive_rule":
        # Current rule-based policy
        resolution = "medium"
        model, metrics = train_local_private_vqc(
            model,
            X,
            y,
            controller_type="rule",
            # resolution=None, # Let controller decide
            epsilon=epsilon,
            delta=delta,
            lambda_penalty=lambda_penalty,
            epochs=epochs
        )
        return model, metrics

    # -------- ADAPTIVE PRIVACY (RL CONTROLLER) --------
    elif mode == "adaptive_rl":
        # RL-based controller
        resolution = "medium" # Initial hint?

        model, metrics = train_local_private_vqc(
            model,
            X,
            y,
            controller_type="rl",
            # resolution=None, # Let RL Agent decide
            epsilon=epsilon,

            delta=delta,
            lambda_penalty=lambda_penalty,
            epochs=epochs,
            rl_agent=rl_agent
        )
        return model, metrics

    else:
        raise ValueError("Unknown training mode")

    # -------- DP ACCOUNTING --------
    if client_id is not None:
        accountant.update_client(client_id, epsilon)
        accountant.update_global(epsilon)

    return model, metrics
