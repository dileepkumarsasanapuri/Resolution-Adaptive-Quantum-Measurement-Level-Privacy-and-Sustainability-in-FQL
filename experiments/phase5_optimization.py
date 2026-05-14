import os
import torch
import numpy as np
import pandas as pd
import time
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.phase4_federated_pamap2 import run_federated_pamap2_logged
from experiments.phase4_federated_eval import run_federated_logged as run_federated_ucihar

RESULTS_DIR = "results/pareto"
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_pareto_analysis():
    """
    Runs federated training with different Epsilon values to generate
    Accuracy vs. Privacy Trade-off Curve (Pareto Frontier).
    """
    epsilon_values = [0.1, 0.5, 1.0, 5.0, 10.0]
    modes = ["adaptive_rl", "static"] # Focus on private modes
    
    records = []

    print("[INFO] Starting Pareto Analysis (Epsilon Sweep)...")
    
    for mode in modes:
        for eps in epsilon_values:
            print(f"\n[PARETO] Running {mode} with Epsilon={eps}...")
            
            # We need to modify the 'train_client' call in the experiment scripts
            # to accept epsilon dynamically. 
            # Currently phase4 scripts hardcode epsilon=0.1.
            # To avoid rewriting them entirely, we can:
            # 1. Modify phase4 scripts to accept epsilon as arg.
            # 2. Or monkey-patch? No, let's modify them.
            
            # Run PAMAP2
            print(f"   -> Starting PAMAP2...")
            df_pamap2 = run_federated_pamap2_logged(mode, epsilon=eps)
            
            # Run UCI HAR
            print(f"   -> Starting UCI HAR...")
            df_ucihar = run_federated_ucihar(mode, epsilon=eps)
            
            # Extract final metrics (average of last 3 rounds for stability)
            # or just take the mean of the whole run? 
            # Reviewers prefer "Converged Performance", so last few rounds.
            
            def get_avg_metrics(df):
                last_3 = df.tail(3)
                return {
                    "accuracy": last_3["accuracy"].mean(),
                    "leakage": last_3["leakage"].mean(),
                    "mia_acc": last_3["mia_accuracy"].mean(),
                    "recon_mse": last_3["recon_mse"].mean()
                }

            m_pamap2 = get_avg_metrics(df_pamap2)
            m_ucihar = get_avg_metrics(df_ucihar)
            
            records.append({
                "dataset": "PAMAP2",
                "mode": mode,
                "epsilon": eps,
                **m_pamap2
            })
            
            records.append({
                "dataset": "UCIHAR",
                "mode": mode,
                "epsilon": eps,
                **m_ucihar
            })
            
    # Save Pareto Results
    pareto_df = pd.DataFrame(records)
    csv_out = os.path.join(RESULTS_DIR, "pareto_results.csv")
    pareto_df.to_csv(csv_out, index=False)
    
    print(f"\n[SUCCESS] Pareto Analysis Complete. Results saved to {csv_out}")
    print(pareto_df)

if __name__ == "__main__":
    run_pareto_analysis()
