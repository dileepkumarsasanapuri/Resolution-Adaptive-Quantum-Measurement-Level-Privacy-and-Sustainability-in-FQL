import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def extract_features(measurements):
    """
    Convert measurement logs into attack features.
    """
    measurements = np.array(measurements)

    return np.array([
        np.mean(measurements),
        np.var(measurements),
        np.max(measurements),
        np.min(measurements),
        # Confidence Gap Features (assuming binary classification p vs 1-p)
        # Gap = |p - (1-p)| = |2p - 1|
        np.mean(np.abs(2 * measurements - 1)),
        np.max(np.abs(2 * measurements - 1))
    ])

def membership_inference_attack(
    member_logs,
    nonmember_logs
):
    """
    Binary classifier to infer membership.
    """
    X = []
    y = []

    for m in member_logs:
        X.append(extract_features(m))
        y.append(1)

    for nm in nonmember_logs:
        X.append(extract_features(nm))
        y.append(0)

    X = np.array(X)
    y = np.array(y)

    clf = LogisticRegression()
    clf.fit(X, y)

    preds = clf.predict(X)
    acc = accuracy_score(y, preds)

    return {
        "attack_accuracy": acc,
        "membership_advantage": acc - 0.5
    }
