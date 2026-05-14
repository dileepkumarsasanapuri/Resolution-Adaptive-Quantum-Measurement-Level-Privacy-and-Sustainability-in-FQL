import torch
import numpy as np
import sys
from quantum.vqc_model import VQC
from quantum.train_local_private import train_local_private_vqc
from data_loader.uci_har_loader import load_uci_har
from data_loader.pamap2_loader import load_pamap2_clients_global_pca

# ===== UCI HAR Dataset =====
print("=" * 60)
print("UCI HAR Dataset Adaptive Privacy Training")
print("=" * 60)

print("[UCI HAR] Loading dataset...", file=sys.stderr, flush=True)
clients_har = load_uci_har("data/uci_har/UCI HAR Dataset")
client_har = list(clients_har.values())[0]

X_har = torch.tensor(client_har.X, dtype=torch.float32)
y_har = torch.tensor(client_har.y, dtype=torch.long)
print(f"[UCI HAR] Dataset: {X_har.shape[0]} samples, {X_har.shape[1]} features", file=sys.stderr, flush=True)

model_har = VQC(n_qubits=X_har.shape[1], n_layers=2)

print(f"[UCI HAR] Starting training...", file=sys.stderr, flush=True)
model_har, metrics_har = train_local_private_vqc(model_har, X_har, y_har)
measurements_har = metrics_har["measurements"]
resolutions_har = metrics_har["resolutions"]

print("\nUCI HAR Resolution usage statistics:")
print({
    "high": resolutions_har.count("high"),
    "medium": resolutions_har.count("medium"),
    "low": resolutions_har.count("low")
})

print("UCI HAR Final leakage variance:", np.var(measurements_har))
print("UCI HAR Energy cost:", metrics_har["energy"])
print("UCI HAR Communication cost:", metrics_har["comm"])

# ===== PAMAP2 Dataset =====
print("\n" + "=" * 60)
print("PAMAP2 Dataset Adaptive Privacy Training")
print("=" * 60)

print("[PAMAP2] Loading dataset...", file=sys.stderr, flush=True)
clients_pamap2 = load_pamap2_clients_global_pca("data/pamap2/PAMAP2_Dataset/Protocol")
client_pamap2 = clients_pamap2[0]  # Use first client

X_pamap2 = torch.tensor(client_pamap2.X, dtype=torch.float32)
y_pamap2 = torch.tensor(client_pamap2.y, dtype=torch.long)
print(f"[PAMAP2] Dataset: {X_pamap2.shape[0]} samples, {X_pamap2.shape[1]} features", file=sys.stderr, flush=True)

model_pamap2 = VQC(n_qubits=X_pamap2.shape[1], n_layers=2)

print(f"[PAMAP2] Starting training...", file=sys.stderr, flush=True)
model_pamap2, metrics_pamap2 = train_local_private_vqc(model_pamap2, X_pamap2, y_pamap2)
measurements_pamap2 = metrics_pamap2["measurements"]
resolutions_pamap2 = metrics_pamap2["resolutions"]

print("\nPAMAP2 Resolution usage statistics:")
print({
    "high": resolutions_pamap2.count("high"),
    "medium": resolutions_pamap2.count("medium"),
    "low": resolutions_pamap2.count("low")
})

print("PAMAP2 Final leakage variance:", np.var(measurements_pamap2))
print("PAMAP2 Energy cost:", metrics_pamap2["energy"])
print("PAMAP2 Communication cost:", metrics_pamap2["comm"])
