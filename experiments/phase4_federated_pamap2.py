import os
import torch
import numpy as np
import pandas as pd
import time
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.model_selection import train_test_split

from quantum.vqc_model import VQC
from federated.server import federated_average
from federated.client_train import train_client
from data_loader.pamap2_loader import load_pamap2_clients_global_pca
from evaluation.accuracy import evaluate_accuracy
from attacks.membership_inference import membership_inference_attack
from attacks.reconstruction_attack import reconstruction_attack
from attacks.reconstruction_attack import reconstruction_attack
from federated.client_inference import get_client_measurements
from privacy.dp_mechanism import DPAccountant
from privacy.theoretical_bounds import compute_measurement_privacy_bound

ROUNDS = 15  # Reduced for practical edge-device feasibility
CLIENTS_PER_ROUND = 9
DATA_DIR = "data/pamap2/PAMAP2_Dataset/Protocol"
RESULTS_DIR = "results"
SEEDS = [42, 100, 2023]

os.makedirs(RESULTS_DIR, exist_ok=True)

# 🔹 Load clients with GLOBAL PCA
clients = load_pamap2_clients_global_pca(DATA_DIR, n_components=8)

# 🔹 Create Global Test Set (20% of each client)
global_X_test = []
global_y_test = []

print(f"[INFO] Splitting client data into Train (80%) and Test (20%)...")
for client in clients:
    X_train, X_test, y_train, y_test = train_test_split(
        client.X, client.y, test_size=0.2, random_state=42
    )
    # Update client with TRAIN data only
    client.X = X_train
    client.y = y_train
    
    # Store TEST data in client for evaluation
    client.X_test = X_test
    client.y_test = y_test
    
    # Collect TEST data
    global_X_test.append(X_test)
    global_y_test.append(y_test)

# Concatenate all test sets into one global test/validation set
global_X_test = np.vstack(global_X_test)
global_y_test = np.concatenate(global_y_test)

# Convert to Tensor once for efficiency
global_X_test_tensor = torch.tensor(global_X_test, dtype=torch.float32)
global_y_test_tensor = torch.tensor(global_y_test, dtype=torch.long)

print(f"[INFO] Global Test Set Size: {len(global_X_test)} samples")


def set_seed(seed):
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def run_federated_pamap2_logged(mode, epsilon=0.1, seed=42):
    csv_path = os.path.join(RESULTS_DIR, f"pamap2_{mode}_eps{epsilon}_seed{seed}.csv")

    if os.path.exists(csv_path):
        print(f"[INFO] Loading cached PAMAP2 results for {mode} seed {seed}")
        return pd.read_csv(csv_path)

    set_seed(seed)
    print(f"[INFO] Running PAMAP2 federated training for {mode} seed {seed}")

    from privacy.rl_controller import RLAgent
    global_rl_agent = None
    if mode == "adaptive_rl":
        global_rl_agent = RLAgent()

    n_qubits = clients[0].X.shape[1]
    global_model = VQC(n_qubits=n_qubits, n_layers=6)

    records = []
    accountant = DPAccountant()
    
    start_time = time.time()

    for r in range(ROUNDS):
        round_start = time.time()
        local_models = []
        local_metrics_list = [] # Collect metrics for aggregation
        round_leakages = []
        round_clients = []

        selected = np.random.choice(
            clients, CLIENTS_PER_ROUND, replace=False
        )

        for client in selected:
            round_clients.append(client.client_id)

            local_model = VQC(n_qubits=n_qubits, n_layers=6)
            local_model.load_state_dict(global_model.state_dict())

            X = torch.tensor(client.X, dtype=torch.float32)
            y = torch.tensor(client.y, dtype=torch.long)

            # Trained on Client's Local Data
            trained_model, metrics = train_client(
                local_model, X, y, mode=mode, epochs=15, epsilon=epsilon, rl_agent=global_rl_agent
            )

            # Use the pre-computed leakage metric (Resolution-Scaled Entropy)
            if "privacy_leakage" in metrics:
                round_leakages.append(metrics["privacy_leakage"])
            else:
                 # Fallback for baseline or if missing
                round_leakages.append(0.0)

            local_models.append(trained_model)
            local_metrics_list.append(metrics)
            
            # ---- ATTACK-BASED LEAKAGE (every 5th round for speed) ----
            run_attacks = (r % 5 == 0) or (r == ROUNDS - 1)
            if run_attacks:
                n_samples = len(client.X)
                member_outputs = metrics["measurements"][-n_samples:]
                nonmember_outputs = get_client_measurements(
                    trained_model, client.X_test, mode=mode, epsilon=epsilon
                )
                min_len = min(len(member_outputs), len(nonmember_outputs))
                mia_res = membership_inference_attack(
                    [[m] for m in member_outputs[:min_len]],
                    [[nm] for nm in nonmember_outputs[:min_len]]
                )
                recon_res = reconstruction_attack(member_outputs, client.X)
                if not hasattr(client, 'attack_metrics'): client.attack_metrics = {}
                client.attack_metrics = {
                    "mia": mia_res["attack_accuracy"],
                    "mse": recon_res["reconstruction_mse"]
                }
            else:
                # Carry forward last known attack metrics
                if not hasattr(client, 'attack_metrics') or not client.attack_metrics:
                    client.attack_metrics = {"mia": 0.5, "mse": 1.0}

        global_model = federated_average(local_models)

        # Evaluate on Global Test Set
        acc = evaluate_accuracy(global_model, global_X_test_tensor, global_y_test_tensor)
        leak = float(np.mean(round_leakages))
        
        # Aggregated Attack Metrics
        avg_mia = np.mean([c.attack_metrics["mia"] for c in selected])
        avg_mse = np.mean([c.attack_metrics["mse"] for c in selected])
        
        # Aggregated Resolution Stats
        total_steps = 0
        res_counts = {"high": 0, "medium": 0, "low": 0}
        
        for m in local_metrics_list: # Need to collect metrics first
            if "resolution_counts" in m:
                for k, v in m["resolution_counts"].items():
                    res_counts[k] += v
                    total_steps += v
            else:
                # Baseline assumes High
                if "resolutions" in m:
                    res_counts["high"] += len(m["resolutions"])
                    total_steps += len(m["resolutions"])
        
        # Calculate Percentages
        if total_steps > 0:
            res_pct = {k: (v / total_steps) * 100 for k, v in res_counts.items()}
        else:
            res_pct = {"high": 0, "medium": 0, "low": 0}

        # DP Accounting
        # User Feedback: "Add DP noise once per round per client. Then compose across rounds."
        # Interpretation: The 'epsilon' parameter controls the privacy budget consumed THIS ROUND.
        # We assume the mechanism inside train_client (whether output perturbation or weight noise)
        # is calibrated to satisfy this 'epsilon' for the round.
        # So we just accumulate 'epsilon' using the advanced composition accountant.
        
        accountant.step(epsilon, 1e-5) 
        current_budget = accountant.get_budget(method="advanced")

        round_time = time.time() - round_start
        elapsed = time.time() - start_time
        eta = (elapsed / (r + 1)) * (ROUNDS - r - 1)

        # Resolution diversity & energy savings
        avg_diversity = np.mean([
            m.get("resolution_diversity", 0.0) for m in local_metrics_list
        ])
        avg_energy_savings = np.mean([
            m.get("energy_savings_pct", 0.0) for m in local_metrics_list
        ])

        # Theoretical privacy bound (dominant resolution this round)
        dominant_res = max(res_counts, key=res_counts.get) if total_steps > 0 else "medium"
        theo_bound = compute_measurement_privacy_bound(dominant_res, epsilon, n_qubits=n_qubits)

        records.append({
            "round": r + 1,
            "leakage": leak,
            "accuracy": acc,
            "mia_accuracy": avg_mia,
            "recon_mse": avg_mse,
            "res_high": res_pct["high"],
            "res_med": res_pct["medium"],
            "res_low": res_pct["low"],
            "cum_epsilon": current_budget["epsilon"],
            "resolution_diversity": avg_diversity,
            "energy_savings_pct": avg_energy_savings,
            "theoretical_mi_bound": theo_bound["mi_bound"],
            "clients": str(sorted(round_clients))
        })

        print(
            f"[{mode.upper()}] Round {r+1:02d}/{ROUNDS} | "
            f"Leakage={max(0.0, leak):.4f} | Acc={acc:.4f} | "
            f"MIA={avg_mia:.2f} | MSE={avg_mse:.4f} | "
            f"Res: H{res_pct['high']:.0f}% M{res_pct['medium']:.0f}% L{res_pct['low']:.0f}% | "
            f"CumEps={current_budget['epsilon']:.2f} | "
            f"Time: {round_time:.1f}s",
            file=sys.stderr, flush=True
        )

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    total_time = time.time() - start_time
    print(f"[INFO] {mode} completed in {total_time:.1f}s. Saved PAMAP2 results to {csv_path}")

    return df



# ---------------- RUN ALL MODES ----------------

if __name__ == "__main__":
    def run_multi_seed(mode):
        dfs = []
        for s in SEEDS:
            df = run_federated_pamap2_logged(mode, seed=s)
            dfs.append(df)
        
        # Aggregate across seeds (numeric columns only)
        combined = pd.concat(dfs)
        numeric_cols = combined.select_dtypes(include="number").columns.tolist()
        agg_df = combined.groupby("round")[numeric_cols].agg(["mean", "std"]).reset_index()
        # Flatten MultiIndex columns
        agg_df.columns = ["_".join(a).strip("_") for a in agg_df.columns.to_flat_index()]
        
        # Save aggregated result
        agg_csv = os.path.join(RESULTS_DIR, f"pamap2_{mode}_agg.csv")
        agg_df.to_csv(agg_csv, index=False)
        return agg_df

    baseline_agg = run_multi_seed("baseline")
    dp_sgd_agg = run_multi_seed("dp_sgd")
    static_agg = run_multi_seed("static")
    adaptive_rule_agg = run_multi_seed("adaptive_rule")
    adaptive_rl_agg = run_multi_seed("adaptive_rl")

    print("\n=== PAMAP2 FINAL AVERAGES (Across %d Seeds, Last Round) ===" % len(SEEDS))
    print(f"{'Mode':<15} | {'Leakage':<17} | {'Accuracy':<17} | {'MIA Acc':<17} | {'Recon MSE':<17}")
    print("-" * 90)

    def print_row(name, agg_df):
        last_round = agg_df.iloc[-1]
        
        l_m, l_s = max(0.0, last_round["leakage_mean"]), last_round["leakage_std"]
        a_m, a_s = last_round["accuracy_mean"], last_round["accuracy_std"]
        m_m, m_s = last_round["mia_accuracy_mean"], last_round["mia_accuracy_std"]
        r_m, r_s = last_round["recon_mse_mean"], last_round["recon_mse_std"]
        
        print(f"{name:<15} | {l_m:.4f} ± {l_s:.4f} | {a_m:.4f} ± {a_s:.4f} | {m_m:.4f} ± {m_s:.4f} | {r_m:.4f} ± {r_s:.4f}")

    print_row("Baseline", baseline_agg)
    print_row("DP-SGD", dp_sgd_agg)
    print_row("Static", static_agg)
    print_row("Adaptive Rule", adaptive_rule_agg)
    print_row("Adaptive RL", adaptive_rl_agg)
    print()