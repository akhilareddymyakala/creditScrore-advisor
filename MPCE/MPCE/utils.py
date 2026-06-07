import numpy as np
from sklearn.neighbors import LocalOutlierFactor
import joblib

# Global Constants exported to app.py
FEATURE_NAMES = ['Income', 'Debt', 'Savings', 'Education', 'Gender']
MUTABLE = [0, 1, 2]  # Indices for Income, Debt, and Savings
EDU_MAP = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}

def get_manifold_detector(training_data):
    """Novelty=True allows us to use .predict on new points."""
    lof = LocalOutlierFactor(n_neighbors=5, novelty=True, contamination=0.1)
    lof.fit(training_data)
    return lof

def row_to_vec(user):
    """Converts SQLite Row to NumPy vector for model input."""
    return np.array([
        user['income'], 
        user['debt'], 
        user['savings'], 
        EDU_MAP.get(user['education'], 0),
        1 if user['gender'] == 'Female' else 0
    ])

def format_delta(original, counterfactual):
    """
    Compares original vs Counterfactual and returns a list of instructions.
    Only checks MUTABLE indices to ensure Actionability.
    """
    changes = []
    for i in MUTABLE:
        diff = counterfactual[i] - original[i]
        # Using a threshold of 1.0 to ignore tiny mathematical noise
        if abs(diff) > 1.0:
            action = "Increase" if diff > 0 else "Decrease"
            changes.append(f"{action} {FEATURE_NAMES[i]} by ${abs(round(diff, 2))}")
            
    return changes 