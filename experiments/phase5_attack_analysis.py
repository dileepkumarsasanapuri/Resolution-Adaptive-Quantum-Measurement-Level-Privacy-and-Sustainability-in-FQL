import numpy as np
import pandas as pd
import time
import sys

from attacks.membership_inference import membership_inference_attack
from attacks.reconstruction_attack import reconstruction_attack

import os
import torch
from quantum.vqc_model import VQC
from federated.client_train import train_client
from data_loader.pamap2_loader import load_pamap2_clients_global_pca

def generate_data_if_needed():
    if os.path.exists("results/baseline_measurements.npy"):
        print("[INFO] Loading existing measurement logs...")
        return

    print("[INFO] Generating synthetic attack data (Membership/Reconstruction)...")
    print("[INFO] This may take a few minutes...", file=sys.stderr, flush=True)
    
    # 1. Load Data (PAMAP2 for demo)
    data_dir = "data/pamap2/PAMAP2_Dataset/Protocol"
    clients = load_pamap2_clients_global_pca(data_dir, n_components=12)
    
    # Split Member / Non-Member
    # Assume first half members, second half non-members
    mid = len(clients) // 2
    members = clients[:mid]
    non_members = clients[mid:]
    
    # Initialize Model
    n_qubits = 12
    global_model = VQC(n_qubits=n_qubits, n_layers=2)
    
    baseline_logs = []
    adaptive_logs = []
    nonmember_logs = []
    ground_truth = []
    
    # 2. Train Members (Baseline & Adaptive)
    # We use the FIRST member for detailed logs usually, or aggregate
    # Let's take samples from one member for clear analysis
    target_client = members[0]
    X = torch.tensor(target_client.X, dtype=torch.float32)
    y = torch.tensor(target_client.y, dtype=torch.long)
    
    # Ground Truth (X)
    # Attack usually tries to reconstruct X from Measurements
    # measurements shape: (steps, 1) or (steps,)
    # X shape: (steps, n_features)
    # reconstruction_attack expects X to compare MSE? 
    # Usually X is the signal we want to recover.
    ground_truth = X.numpy()
    
    # Baseline Run
    print("[Phase5] Training baseline model...", file=sys.stderr, flush=True)
    local_model = VQC(n_qubits=n_qubits, n_layers=2)
    local_model.load_state_dict(global_model.state_dict())
    _, m_base = train_client(local_model, X, y, mode="baseline", epochs=1)
    baseline_logs = np.array(m_base["measurements"])
    print("[Phase5] Baseline training complete", file=sys.stderr, flush=True)

    # Adaptive Run
    print("[Phase5] Training adaptive model...", file=sys.stderr, flush=True)
    local_model = VQC(n_qubits=n_qubits, n_layers=2)
    local_model.load_state_dict(global_model.state_dict())
    _, m_adapt = train_client(local_model, X, y, mode="adaptive_rule", epochs=1) 
    # Private training returns scalar measurements (DP output) in `measurements`
    adaptive_logs = np.array(m_adapt["measurements"])
    print("[Phase5] Adaptive training complete", file=sys.stderr, flush=True)
    
    # 3. Non-Members (Baseline for reference?)
    # Run on a non-member to get distribution of "unseen" data
    if len(non_members) > 0:
        print("[Phase5] Training non-member model...", file=sys.stderr, flush=True)
        nm_client = non_members[0]
        X_nm = torch.tensor(nm_client.X, dtype=torch.float32)
        y_nm = torch.tensor(nm_client.y, dtype=torch.long)
        
        # We need "Adaptive" logs for non-members to do MIA against Adaptive model?
        # Or usually MIA compares Member(Adaptive) vs NonMember(Adaptive).
        local_model = VQC(n_qubits=n_qubits, n_layers=2)
        local_model.load_state_dict(global_model.state_dict())
        _, m_nm = train_client(local_model, X_nm, y_nm, mode="adaptive_rule", epochs=1)
        nonmember_logs = np.array(m_nm["measurements"])
        print("[Phase5] Non-member training complete", file=sys.stderr, flush=True)
    else:
        # Fallback if no non-members
        nonmember_logs = adaptive_logs # Mock

    # Save
    os.makedirs("results", exist_ok=True)
    np.save("results/baseline_measurements.npy", baseline_logs)
    np.save("results/adaptive_measurements.npy", adaptive_logs)
    np.save("results/nonmember_measurements.npy", nonmember_logs)
    np.save("results/ground_truth_signals.npy", ground_truth)
    
    print("[INFO] Data generated and saved.")

# Generate before loading
generate_data_if_needed()

# ---------------------------------------------------
# 1. LOAD MEASUREMENT LOGS
# ---------------------------------------------------
# Example: logs saved during federated training
baseline_logs = np.load("results/baseline_measurements.npy", allow_pickle=True)
adaptive_logs = np.load("results/adaptive_measurements.npy", allow_pickle=True)

# Non-member logs can be from held-out clients
nonmember_logs = np.load("results/nonmember_measurements.npy", allow_pickle=True)

# ---------------------------------------------------
# 2. MEMBERSHIP INFERENCE ATTACK
# ---------------------------------------------------
mia_results = membership_inference_attack(
    member_logs=adaptive_logs,
    nonmember_logs=nonmember_logs
)

print("\n=== Membership Inference Attack ===")
print("Attack Accuracy:", mia_results["attack_accuracy"])
print("Membership Advantage:", mia_results["membership_advantage"])

# ---------------------------------------------------
# 3. RECONSTRUCTION ATTACK
# ---------------------------------------------------
# Ground-truth sensor data (held-out)
ground_truth = np.load("results/ground_truth_signals.npy")

recon_results = reconstruction_attack(
    measurements=adaptive_logs,
    ground_truth=ground_truth
)

print("\n=== Reconstruction Attack ===")
print("Reconstruction MSE:", recon_results["reconstruction_mse"])

# ---------------------------------------------------
# 4. SAVE RESULTS
# ---------------------------------------------------
df = pd.DataFrame([{
    "mia_accuracy": mia_results["attack_accuracy"],
    "mia_advantage": mia_results["membership_advantage"],
    "reconstruction_mse": recon_results["reconstruction_mse"]
}])

df.to_csv("results/attack_evaluation.csv", index=False)
print("\n[INFO] Attack results saved to results/attack_evaluation.csv")
