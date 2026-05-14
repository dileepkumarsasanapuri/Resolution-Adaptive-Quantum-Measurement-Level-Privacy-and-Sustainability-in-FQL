import torch
import numpy as np
from quantum.vqc_model import VQC
from quantum.train_local import train_local_vqc
from data_loader.uci_har_loader import load_uci_har

# Load Phase-1 clients
clients = load_uci_har("data/uci_har/UCI HAR Dataset")

# Pick ONE client
client = list(clients.values())[0]

X = torch.tensor(client.X, dtype=torch.float32)
y = torch.tensor(client.y, dtype=torch.long)

# Quantum model
model = VQC(n_qubits=X.shape[1], n_layers=2)

# Train locally
leakage = train_local_vqc(model, X, y)

print(f"Collected {len(leakage)} raw quantum measurements")

# Leakage statistics
leakage = np.array(leakage)
print("Mean measurement:", leakage.mean())
print("Std measurement:", leakage.std())
