from quantum.inference_local_private import inference_local_private_vqc
import torch

def get_client_measurements(
    model,
    X,
    mode="baseline",
    epsilon=0.5,
    delta=1e-5
):
    """
    Wrapper to get measurements for a client's data (Test/Non-Member).
    """
    # Ensure X is tensor
    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X, dtype=torch.float32)
        
    measurements = inference_local_private_vqc(
        model,
        X,
        mode=mode,
        epsilon=epsilon,
        delta=delta
    )
    return measurements
