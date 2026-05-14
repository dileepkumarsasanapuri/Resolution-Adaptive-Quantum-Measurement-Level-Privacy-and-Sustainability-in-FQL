from data_loader.uci_har_loader import load_uci_har
from data_loader.pamap2_loader import load_pamap2_clients_global_pca
import os
def check_clients(clients, name):
    print(f"\n{name}")
    print(f"Total Clients: {len(clients)}")
    for c in clients[:3]:
        print(
            f"Client {c.client_id}: "
            f"samples={len(c.X)} dim={c.X.shape[1]}"
        )

if __name__ == "__main__":
    # -------- UCI-HAR --------
    uci_clients = load_uci_har("data/uci_har/UCI HAR Dataset")
    check_clients(list(uci_clients.values()), "UCI-HAR")

    # -------- PAMAP2 (GLOBAL PCA) --------
    pamap_clients = load_pamap2_clients_global_pca(
        "data/pamap2/PAMAP2_Dataset/Protocol",
        n_components=12
    )
    check_clients(pamap_clients, "PAMAP2")
