import numpy as np
import pandas as pd
import os
from sklearn.decomposition import PCA
from preprocessing.normalize import normalize_features
from preprocessing.quantum_encode import angle_encode
from federated.client_dataset import ClientDataset

def extract_windows(X, y, window_size=200):
    Xw, yw = [], []
    for i in range(0, len(X) - window_size, window_size):
        window = X[i:i+window_size]
        Xw.append(
            np.concatenate([window.mean(axis=0), window.std(axis=0)])
        )
        yw.append(y[i])
    return np.array(Xw), np.array(yw)


def load_all_pamap2_raw(data_dir):
    """
    Load raw windowed features for ALL subjects (for global PCA fitting).
    """
    all_X = []
    subject_data = {}

    for fname in sorted(os.listdir(data_dir)):
        if not fname.startswith("subject"):
            continue

        sid = fname.replace("subject", "").replace(".dat", "")
        df = pd.read_csv(f"{data_dir}/{fname}", sep=" ", header=None)
        df = df.dropna()

        y = df[1].values
        hr = df[2].values.reshape(-1, 1)

        imu_cols = (
            list(range(5, 11)) +
            list(range(22, 28)) +
            list(range(39, 45))
        )
        imu = df[imu_cols].values

        X = np.hstack([hr, imu])
        Xw, yw = extract_windows(X, y)

        subject_data[sid] = (Xw, yw)
        all_X.append(Xw)

    all_X = np.vstack(all_X)
    return all_X, subject_data


def load_pamap2_clients_global_pca(data_dir, n_components=12):
    """
    FINAL PAMAP2 LOADER:
    - Global PCA
    - Fixed feature dimension
    - Federated-safe
    """
    all_X, subject_data = load_all_pamap2_raw(data_dir)

    # Normalize globally
    all_X = normalize_features(all_X)

    # Global PCA
    pca = PCA(n_components=n_components)
    all_X_pca = pca.fit_transform(all_X)
    
    # 🔹 GLOBAL Normalization after PCA (Crucial for VQC Angle Embedding)
    # This ensures all clients map to [0, 1] consistently
    all_X_pca = normalize_features(all_X_pca)

    clients = []
    start_idx = 0
    
    # subject_data is a dict, but in Py3.7+ it preserves insertion order
    # load_all_pamap2_raw inserts in sorted filename order, so we can iterate safely
    for sid, (raw_Xw, yw) in subject_data.items():
        n_samples = len(raw_Xw)
        end_idx = start_idx + n_samples
        
        # Extract this client's slice from the globally normalized data
        Xw = all_X_pca[start_idx:end_idx]
        start_idx = end_idx
        
        # Angle Encode
        Xw = angle_encode(Xw)

        clients.append(
            ClientDataset(
                client_id=sid,
                X=Xw,
                y=yw,
                sensitive=True
            )
        )

    return clients
