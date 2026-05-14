import numpy as np
from sklearn.metrics import mean_squared_error

def reconstruction_attack(
    measurements,
    ground_truth
):
    """
    Simple linear reconstruction attack.
    """
    measurements = np.array(measurements)
    ground_truth = np.array(ground_truth)

    # Normalize shapes
    measurements = measurements.reshape(len(measurements), -1)
    ground_truth = ground_truth.reshape(len(ground_truth), -1)

    # Least-squares reconstruction
    W = np.linalg.pinv(measurements) @ ground_truth
    reconstructed = measurements @ W

    mse = mean_squared_error(ground_truth, reconstructed)

    return {
        "reconstruction_mse": mse
    }
