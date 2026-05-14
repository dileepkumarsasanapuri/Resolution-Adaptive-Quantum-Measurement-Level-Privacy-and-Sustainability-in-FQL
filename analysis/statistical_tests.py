import os
import pandas as pd
import numpy as np
from scipy import stats
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS_DIR = "results"

def load_results(dataset, mode):
    """Loads results for a specific dataset and mode."""
    # Try different epsilon files if needed, or the main one
    # For main comparison, we usually use the "Best" configuration (e.g., epsilon=0.1 or 0.5)
    # Let's assume the standard filenames first
    path = os.path.join(RESULTS_DIR, f"{dataset}_{mode}.csv")
    if not os.path.exists(path):
        # Try finding ANY file matching pattern? 
        # For now, warn and return None
        print(f"[WARN] File not found: {path}")
        return None
    return pd.read_csv(path)

def perform_tests():
    datasets = ["pamap2", "ucihar"]
    modes = ["baseline", "adaptive_rl"]
    
    print("\n=== STATISTICAL SIGNIFICANCE TESTS ===\n")
    
    for ds in datasets:
        print(f"--- Dataset: {ds.upper()} ---")
        df_base = load_results(ds, "baseline")
        df_prop = load_results(ds, "adaptive_rl")
        
        if df_base is None or df_prop is None:
            print("Skipping due to missing data.\n")
            continue
            
        # Metrics to compare
        metrics = ["accuracy", "leakage", "mia_accuracy", "recon_mse"]
        
        for met in metrics:
            if met not in df_base.columns or met not in df_prop.columns:
                continue
                
            base_vals = df_base[met].values
            prop_vals = df_prop[met].values
            
            # 1. Independent T-Test (assuming normal distrib, equal var)
            t_stat, p_val_t = stats.ttest_ind(base_vals, prop_vals)
            
            # 2. Wilcoxon Signed-Rank Test (non-parametric, paired if rounds align)
            # Since rounds are sequential and same seed? No, Federated selection might differ
            # unless seeded. But they are paired by 'Round Index'.
            # Let's use Wilcoxon Signed-Rank
            try:
                w_stat, p_val_w = stats.wilcoxon(base_vals, prop_vals)
            except ValueError:
                # Happens if all diffs are zero
                p_val_w = 1.0
            
            # 3. Cohen's d (Effect Size)
            pooled_std = np.sqrt((np.std(base_vals)**2 + np.std(prop_vals)**2) / 2)
            cohens_d = (np.mean(prop_vals) - np.mean(base_vals)) / pooled_std
            
            print(f"Metric: {met}")
            print(f"  Baseline Mean: {np.mean(base_vals):.4f} | Proposed Mean: {np.mean(prop_vals):.4f}")
            print(f"  P-Value (T-test): {p_val_t:.4e} {'(*)' if p_val_t < 0.05 else ''}")
            print(f"  P-Value (Wilcoxon): {p_val_w:.4e} {'(*)' if p_val_w < 0.05 else ''}")
            print(f"  Cohen's d: {cohens_d:.4f}")
            print("")

if __name__ == "__main__":
    perform_tests()
