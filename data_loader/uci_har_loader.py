import os
import numpy as np
from sklearn.decomposition import PCA
from preprocessing.normalize import normalize_features
from preprocessing.quantum_encode import angle_encode
from federated.client_dataset import ClientDataset

def load_uci_har(base_path,n_components=12):
    """
    UCI-HAR:
    - Uses official 561-feature vector
    - Each subject = one federated client
    """
    x_train=np.loadtxt(os.path.join(base_path,"train","x_train.txt"))
    y_train=np.loadtxt(os.path.join(base_path,"train","y_train.txt")).astype(int)
    subjects=np.loadtxt(os.path.join(base_path,"train","subject_train.txt")).astype(int)

    # PCA
    pca = PCA(n_components=n_components)
    x_reduced = pca.fit_transform(x_train)
    
    # 🔹 GLOBAL Normalization after PCA
    x_reduced = normalize_features(x_reduced)
    
    # Angle Encoding
    x_encoded = angle_encode(x_reduced)

    clients = {}
    for subject_id in np.unique(subjects):
        idx = subjects == subject_id
        clients[subject_id] = ClientDataset(
            client_id=subject_id,
            X=x_encoded[idx],
            y=y_train[idx],
            sensitive=True
        )
    return clients
