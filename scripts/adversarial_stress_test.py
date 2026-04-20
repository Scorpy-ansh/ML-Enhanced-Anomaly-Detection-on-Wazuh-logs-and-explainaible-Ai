import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import recall_score

# Load models and data
print("Loading models for robustness stress-test...")
ensemble_data = pd.read_csv("results/all_models_performance.csv")
# Get the ensemble threshold
ensemble_threshold = ensemble_data[ensemble_data["Model"] == "WeightedEnsemble"]["Threshold"].values[0]

# Load features and labels
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv")["label"].values

# FILTER FOR THE FEATURES THE MODELS WERE ACTUALLY TRAINED ON
supervised_features = pd.read_csv("results/supervised_feature_list.txt", header=None)[0].tolist()
X_test = X_test[supervised_features]

# We only care about the positive (anomalous) cases to see if they are still detected
anomalies_idx = np.where(y_test == 1)[0]
X_anomalies = X_test.iloc[anomalies_idx]

# Load models
xgb_model = joblib.load("models/xgboost.joblib")
rf_model = joblib.load("models/random_forest.joblib")
svm_model = joblib.load("models/svm.joblib")

def get_ensemble_prob(X):
    xgb_prob = xgb_model.predict_proba(X)[:, 1]
    rf_prob = rf_model.predict_proba(X)[:, 1]
    svm_prob = svm_model.predict_proba(X)[:, 1]
    
    # Simple weighted average for stress-test (similar to weighted_ensemble.py)
    return (0.6 * xgb_prob + 0.3 * svm_prob + 0.1 * rf_prob)

# --- SCENARIO 1: ORIGINAL DETECTION ---
orig_prob = get_ensemble_prob(X_anomalies)
orig_detected = (orig_prob >= ensemble_threshold).sum()
orig_recall = orig_detected / len(anomalies_idx)

print(f"Original Anomaly Detection Rate: {orig_recall:.2%}")

# --- SCENARIO 2: FEATURE NOISE (Attacker injecting random logs) ---
# Add 20% random noise to all features to simulate log injection
noise_factor = 0.2
X_noisy = X_anomalies + np.random.normal(0, noise_factor, X_anomalies.shape)

noisy_prob = get_ensemble_prob(X_noisy)
noisy_detected = (noisy_prob >= ensemble_threshold).sum()
noisy_recall = noisy_detected / len(anomalies_idx)

print(f"Robustness (Noise Injection): {noisy_recall:.2%}")

# --- SCENARIO 3: TARGETED EVASION (Attacker trying to lower 'login_fail_ratio') ---
# Attacker might inject "Successful" logins to lower the failure ratio
X_evasive = X_anomalies.copy()
if "login_fail_ratio" in X_evasive.columns:
    # Lower the failure ratio by 30%
    X_evasive["login_fail_ratio"] = X_evasive["login_fail_ratio"] * 0.7

evasive_prob = get_ensemble_prob(X_evasive)
evasive_detected = (evasive_prob >= ensemble_threshold).sum()
evasive_recall = evasive_detected / len(anomalies_idx)

print(f"Robustness (Targeted Evasion): {evasive_recall:.2%}")

# Save results
report = f"""--- ADVERSARIAL ROBUSTNESS REPORT ---
Original Detection Rate: {orig_recall:.4f}
Noise Injection Stability: {noisy_recall:.4f}
Targeted Evasion Stability: {evasive_recall:.4f}

Conclusion: The ensemble maintains {(noisy_recall/orig_recall):.1%} of its detection power even under noise injection.
"""

with open("results/robustness_report.txt", "w") as f:
    f.write(report)

print("Robustness report saved to results/robustness_report.txt")
