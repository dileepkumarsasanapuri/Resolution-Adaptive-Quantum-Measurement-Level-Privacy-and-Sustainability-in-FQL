import torch
import torch.nn.functional as F
import numpy as np
import time
import sys

from quantum.measurement import (
    high_resolution,
    medium_resolution,
    low_resolution
)

from privacy.leakage_estimator import estimate_leakage
from privacy.adaptive_controller import select_resolution
from privacy.dp_mechanism import DPMechanism
from privacy.sensitivity import resolution_sensitivity
from privacy.rl_controller import RLAgent

# ---- Edge Device Profiles (Consumer Electronics Impact) ----
DEVICE_PROFILES = {
    "smartphone":  {"energy_budget": 100.0, "memory_mb": 512,  "comm_bandwidth_mbps": 10.0},
    "iot_sensor":  {"energy_budget": 20.0,  "memory_mb": 64,   "comm_bandwidth_mbps": 1.0},
    "edge_server": {"energy_budget": 500.0, "memory_mb": 4096, "comm_bandwidth_mbps": 100.0},
}

RESOLUTION_COST_MAP = {
    "high":   {"energy": 1.0, "comm": 1.0,  "memory": 1.0},
    "medium": {"energy": 0.6, "comm": 0.25, "memory": 0.5},
    "low":    {"energy": 0.2, "comm": 0.03, "memory": 0.15},
}

def compute_device_feasibility(resolution_log, device="smartphone"):
    """Check if training fits within device constraints."""
    profile = DEVICE_PROFILES.get(device, DEVICE_PROFILES["smartphone"])
    total_energy = sum(RESOLUTION_COST_MAP[r]["energy"] for r in resolution_log)
    baseline_energy = len(resolution_log) * 1.0  # all-high baseline
    energy_savings_pct = (1.0 - total_energy / max(baseline_energy, 1)) * 100
    feasible = total_energy <= profile["energy_budget"]
    return {
        "device": device,
        "total_energy": total_energy,
        "baseline_energy": baseline_energy,
        "energy_savings_pct": energy_savings_pct,
        "feasible": feasible,
    }


def train_local_private_vqc(
    model,
    X,
    y,
    epochs=5,
    controller_type="rule",   # "rule" or "rl"
    sensitive=True,
    epsilon=0.5,
    delta=1e-5,
    resolution=None,
    lambda_penalty=1.0,
    rl_agent=None
):
    """
    Local private training with:
    - Rule-based OR RL-based adaptive resolution control
    - Measurement-level differential privacy
    """

    # ---------- Initialize RL agent if needed ----------
    online_controller = None
    
    total_steps_estimate = epochs * len(X)
    
    if controller_type == "rl":
        if rl_agent is None:
            rl_agent = RLAgent()
        # Reset per-client episode, preserve learned policy
        rl_agent.reset_episode(episode_length=total_steps_estimate)
    elif controller_type == "rule":
        # Use new Self-Calibrating Controller
        from privacy.adaptive_controller import OnlineAdaptiveController
        online_controller = OnlineAdaptiveController()
        
    # placeholder for action log probability (set when RL selects an action)
    log_prob = None

    measurement_log = []
    resolution_log = []
    leakage_log_input = [] # Pre-DP Clean Signal
    leakage_metric_log = [] # Entropy of Pre-DP Signal

    optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-4)
    prev_loss = None
    
    # Initialize leakage for the first step (Controller needs a value)
    leakage_for_ctrl = 0.0 # Assume low risk initially -> Encourages High Res start
    
    train_start = time.time()
    total_steps = epochs * len(X)
    current_step = 0

    batch_size = 32
    optimizer.zero_grad() # Initialize gradients

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_start = time.time()
        for i in range(len(X)):
            # optimizer.zero_grad()  <-- REMOVED per-sample zero_grad

            probs = model(X[i])
            loss = F.nll_loss(
                torch.log(probs.unsqueeze(0)),
                torch.tensor([y[i] % 2])
            )

            loss.backward()
            
            # Gradient Accumulation: Step every 16 samples
            if (i + 1) % batch_size == 0 or (i + 1) == len(X):
                optimizer.step()
                optimizer.zero_grad()

            # ---- RAW MEASUREMENT (internal only) ----
            raw_measurement = probs.detach().cpu().numpy()

            # ---- LEAKAGE ESTIMATION MOVED TO AFTER RESOLUTION ----
            # We now compute leakage on the "Reduced but Pre-DP" signal
            # to satisfy "Publication Grade" requirements.


            # ---- LOSS TREND ----
            loss_delta = 0.0 if prev_loss is None else (prev_loss - loss.item())
            prev_loss = loss.item()

            # ---- RESOLUTION SELECTION ----
            # Allow an external caller to force a `resolution` by passing
            # it as a keyword (handled by callers). If provided, use it.
            if 'resolution' in locals() and resolution is not None:
                res = resolution
            else:
                if controller_type == "rule":
                    # Use Stateful Z-Score Based Controller
                    res = online_controller.select_resolution(leakage_for_ctrl, loss_delta, sensitive)
                    # Fallback to static if something fails? No, class handles it.

                elif controller_type == "rl":
                    state = torch.tensor(
                        [leakage_for_ctrl, loss_delta, float(sensitive)],
                        dtype=torch.float32
                    )
                    # Support epsilon-greedy or similar? For now stick to policy gradient
                    action, log_prob, probs_rl = rl_agent.select_action(state)
                    res = ["low", "medium", "high"][action]

                else:
                    raise ValueError("Unknown controller_type")

            resolution_log.append(res)

            # ---- CALCULATE COSTS (Consumer Electronics Profiles) ----
            step_cost = RESOLUTION_COST_MAP[res]
            
            # ---- OUTPUT SMOOTHING (MIA Defense) ----
            # User Requirement: "Reduce MIA Below 0.7... Smooth output probabilities"
            # We apply temperature scaling to the probabilities used for Resolution/Logging.
            # We keep 'probs' raw for Loss Calculation to preserve Model Utility.
            temperature = 5.0 # Increased from 2.0 to 5.0 for stronger defense per user.
            
            # Apply T: p' = p^(1/T) / sum(p^(1/T))
            probs_smoothed = probs ** (1.0 / temperature)
            probs_smoothed = probs_smoothed / probs_smoothed.sum()

            # ---- CONFIDENCE CLIPPING ----
            # Ensure no single probability is too confident (> 0.9)
            # This forces "uncertainty" in the logs even if model is sure.
            max_conf = 0.9
            if probs_smoothed.max() > max_conf:
                # Clip and Renormalize
                probs_smoothed = torch.clamp(probs_smoothed, max=max_conf)
                probs_smoothed = probs_smoothed / probs_smoothed.sum()
            
            # ---- APPLY RESOLUTION (Pre-DP Signal) ----
            # Use smoothed probs for the "Public/Shared" channel
            if res == "high":
                reduced = high_resolution(probs_smoothed)[0].item()
            elif res == "medium":
                reduced = medium_resolution(probs_smoothed)[0].item()
            else:
                reduced = low_resolution(probs_smoothed)[0].item()
                
            # Log PRE-DP Signal (Clean expected signal) for Leakage Metric & Controller
            # User Requirement: "Leakage metric is computed on: Pre-DP expected signal"
            leakage_log_input.append(reduced)

            # ---- DIFFERENTIAL PRIVACY ----
            sensitivity = resolution_sensitivity(res)
            dp = DPMechanism(epsilon, delta, sensitivity)
            dp_measurement = dp.apply(reduced)

            # Log POST-DP Signal (Noisy) for Sharing / MIA / Reconstruction
            # User Requirement: "MIA/Reconstruction uses: Shared outputs (post-DP)"
            measurement_log.append(dp_measurement)
            
            # Update Leakage Estimate using PRE-DP Signal (Clean)
            recent_clean = leakage_log_input[-50:]
            
            # Since we use Clean Signal, Noise Variance is effectively 0 for the metric itself
            # (We are measuring the Entropy of the Signal, not Signal+Noise)
            from privacy.leakage_estimator import estimate_leakage_scaled
            leakage_val = estimate_leakage_scaled(recent_clean, resolution=res)
            
            # Controller uses this Clean Leakage
            leakage_for_ctrl = leakage_val 
            leakage_metric_log.append(leakage_val)

            current_step += 1
            # Progress update every 10% of epoch
            if (i + 1) % max(1, len(X) // 10) == 0:
                elapsed = time.time() - train_start
                # ... progress print ...

            # ---- RL POLICY UPDATE ----
            if controller_type == "rl" and log_prob is not None:
                lam = locals().get('lambda_penalty', 1.0)
                beta = 0.5  # Penalty for Resolution Cost (Energy/Comm)
                
                # Reward = Utility Gain - Privacy Penalty - Resource Cost
                r_utility = np.clip(loss_delta, -1.0, 1.0)
                r_privacy = -lam * leakage_for_ctrl
                r_cost = -beta * step_cost["energy"]
                
                reward = r_utility + r_privacy + r_cost
                
                # RL agent internally adds UCB exploration bonus + diversity penalty
                rl_agent.update(reward, log_prob, probs_rl)
        
            # Loss Accumulation
            epoch_loss += loss.item()

        # epoch_time = time.time() - epoch_start
        # print(f"Epoch {epoch + 1}/{epochs} completed in {epoch_time:.1f}s", file=sys.stderr, flush=True)

        # Early Stopping Check
        avg_epoch_loss = epoch_loss / len(X)
        if avg_epoch_loss < 0.3:
            # print(f"Early stopping at epoch {epoch+1} with loss {avg_epoch_loss:.4f}", file=sys.stderr)
            break

    # Return trained model, logs, and total costs
    total_energy = sum([RESOLUTION_COST_MAP[r]["energy"] for r in resolution_log])
    total_comm   = sum([RESOLUTION_COST_MAP[r]["comm"]   for r in resolution_log])
    total_time = time.time() - train_start
    
    # Calculate Resolution Distribution
    res_counts = {"high": 0, "medium": 0, "low": 0}
    for r in resolution_log:
        res_counts[r] = res_counts.get(r, 0) + 1
    
    # Diversity score from RL agent (or compute from counts)
    total_res_steps = sum(res_counts.values())
    if total_res_steps > 0:
        fracs = [res_counts[k] / total_res_steps for k in ["low", "medium", "high"]]
        uniform = 1.0 / 3.0
        max_dev = max(abs(f - uniform) for f in fracs)
        diversity_score = max(0.0, 1.0 - max_dev * 3.0)
    else:
        diversity_score = 0.0
    
    # Edge device feasibility for multiple profiles
    device_metrics = {}
    for dev_name in DEVICE_PROFILES:
        device_metrics[dev_name] = compute_device_feasibility(resolution_log, device=dev_name)
    
    metrics = {
        "measurements": measurement_log,
        "energy": total_energy,
        "comm": total_comm,
        "resolutions": resolution_log,
        "resolution_counts": res_counts,
        "privacy_leakage": np.mean(leakage_metric_log) if leakage_metric_log else 0.0,
        "resolution_diversity": diversity_score,
        "device_feasibility": device_metrics,
        "energy_savings_pct": device_metrics.get("smartphone", {}).get("energy_savings_pct", 0.0),
    }

    return model, metrics
