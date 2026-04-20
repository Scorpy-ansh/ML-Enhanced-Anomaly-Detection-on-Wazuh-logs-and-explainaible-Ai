import os
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

os.makedirs("results", exist_ok=True)

bf = pd.read_csv("data/behavior_features.csv")
n = len(bf)
split_idx = int(n * 0.8)
test_df = bf.iloc[split_idx:].reset_index(drop=True)

X_test_full = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").values.ravel()

feat_list_path = "results/supervised_feature_list.txt"
if os.path.exists(feat_list_path):
    with open(feat_list_path, "r", encoding="utf-8") as f:
        cols = [line.strip() for line in f if line.strip()]
    cols = [c for c in cols if c in X_test_full.columns]
    X_test = X_test_full[cols].copy()
else:
    X_test = X_test_full.copy()
y_test = pd.read_csv("data/y_test.csv").values.ravel()
rf = joblib.load("models/xgboost.joblib")
rf_prob = rf.predict_proba(X_test.values)[:, 1]
rf_pred = (rf_prob >= 0.5).astype(int)

# Use TreeExplainer for XGBoost
try:
    import shap
    explainer = shap.TreeExplainer(rf)
    # XGBoost shap values are often a single array for binary classification
    shap_v = explainer.shap_values(X_test.values)
    if isinstance(shap_v, list):
        shap_values = shap_v[1]
    else:
        shap_values = shap_v
    
    top_features = []
    for i in range(len(X_test)):
        vals = np.abs(shap_values[i])
        idxs = np.argsort(vals)[-3:][::-1]
        feats = [X_test.columns[j] for j in idxs]
        top_features.append("; ".join(feats))
except Exception as e:
    print(f"SHAP error: {e}")
    top_features = [""] * len(X_test)

iso_path = "results/isolation_forest_test.csv"
if os.path.exists(iso_path):
    iso_df = pd.read_csv(iso_path)
    iso_score = iso_df["iso_score"].values
    iso_pred = iso_df["iso_anomaly"].values
else:
    iso_score = np.zeros(len(X_test))
    iso_pred = np.zeros(len(X_test))

try:
    import lime
    from lime.lime_tabular import LimeTabularExplainer
    X_train_full = pd.read_csv("data/X_train.csv")
    if os.path.exists(feat_list_path):
        X_train = X_train_full[cols].values
        feature_names = cols
    else:
        X_train = X_train_full.values
        feature_names = list(X_train_full.columns)
        
    # Load RandomForest specifically for LIME (more stable)
    rf_lime = joblib.load("models/random_forest.joblib")
    
    lime_explainer = LimeTabularExplainer(
        X_train,
        mode="classification",
        feature_names=feature_names,
        discretize_continuous=True,
        verbose=False
    )
    # Generate LIME for ALL anomalies (where either model flagged it)
    # This provides a second opinion for every alert
    anomaly_idxs = np.where((rf_pred == 1) | (iso_pred == 1))[0]
    
    # If no anomalies, still explain top 20 suspicious rows just in case
    if len(anomaly_idxs) == 0:
        anomaly_idxs = np.argsort(-rf_prob)[:20]
        
    print(f"Generating LIME explanations for {len(anomaly_idxs)} alerts using RandomForest...")
    lime_rows = []
    for i in anomaly_idxs:
        try:
            exp = lime_explainer.explain_instance(
                X_test.values[i],
                rf_lime.predict_proba,
                num_features=5,
                top_labels=1
            )
            pairs = exp.as_list(label=1)
            lime_rows.append({
                "row_index": int(i),
                "explanation": "; ".join([f"{k}={v:.3f}" for k, v in pairs])
            })
        except Exception:
            continue
    pd.DataFrame(lime_rows).to_csv("results/lime_explanations.csv", index=False)
except Exception as e:
    print(f"LIME setup error: {e}")
    pass

def mitre_map(row):
    s = []
    # --- BRUTE FORCE (T1110) ---
    if row.get("login_fail_ratio", 0) > 0.8:
        s.append("T1110 - Brute Force (High Fail Ratio)")
    elif row.get("failed_logins", 0) > 10:
        s.append("T1110.001 - Password Guessing (Persistent)")
    elif row.get("failed_logins", 0) > 3:
        s.append("T1110.003 - Password Spraying (Multi-User Attempt)")
        
    # --- DISCOVERY (T1046, T1083, T1078, T1016) ---
    if row.get("network_conn_1h", 0) > 40:
        s.append("T1046 - Network Service Discovery (High Volume)")
    if row.get("unique_users", 0) > 5:
        s.append("T1078 - Valid Accounts (Account Discovery)")
    if row.get("file_changes", 0) > 8:
        s.append("T1083 - File and Directory Discovery (High I/O)")
    if row.get("unique_src_ips", 0) > 50:
        s.append("T1016 - System Network Configuration Discovery (High IP Diversity)")
    elif row.get("unique_src_ips", 0) > 10:
        s.append("T1018 - Remote System Discovery (Scanning)")
        
    # --- EXECUTION (T1059, T1053) ---
    if row.get("process_starts", 0) > 15:
        s.append("T1059 - Command and Scripting Interpreter (Process Burst)")
    elif row.get("process_starts", 0) > 5:
        s.append("T1053 - Scheduled Task/Job (Automated Execution)")
        
    # --- INITIAL ACCESS / PERSISTENCE (T1583, T1566) ---
    if row.get("ti_hits", 0) > 0:
        s.append("T1583 - Acquire Infrastructure (Threat Intel Hit)")
    if row.get("ip_user_ratio", 0) > 2.5:
        s.append("T1566 - Phishing (Unusual IP/User Ratio)")
    
    # --- LATERAL MOVEMENT (T1021) ---
    if row.get("network_connections", 0) > 20:
        s.append("T1021 - Remote Services (Lateral Movement)")
        
    if not s:
        s.append("Normal Behavior")
    return " | ".join(s)

def generate_narrative(row, top_feats):
    """Generates a detailed human-readable narrative explanation."""
    reasons = []
    
    # 1. Login Logic
    if row.get("login_fail_ratio", 0) > 0.8:
        reasons.append(f"a very high login failure ratio ({row['login_fail_ratio']:.2%}), suggesting an active brute force attack")
    elif row.get("failed_logins", 0) > 5:
        reasons.append(f"an unusual spike of {int(row['failed_logins'])} failed logins in a short period")
    
    # 2. Network Logic
    if row.get("unique_src_ips", 0) > 3:
        reasons.append(f"connections from {int(row['unique_src_ips'])} different source IPs, which is abnormal for this host")
    
    # 3. Process/File Logic
    if row.get("process_starts", 0) > 20:
        reasons.append(f"a sudden burst of {int(row['process_starts'])} new processes being executed")
    
    # 4. Threat Intel
    if row.get("ti_hits", 0) > 0:
        reasons.append("direct correlation with known malicious indicators (Threat Intel hits)")

    # 5. Top SHAP/LIME Features
    if top_feats:
        feats = top_feats.split("; ")[:2]
        reasons.append(f"statistical anomalies in {', '.join(feats)}")

    if not reasons:
        return "Anomaly detected due to a combination of minor deviations from the host's normal behavioral baseline."
    
    narrative = "This alert was triggered primarily due to " + ", ".join(reasons[:-1])
    if len(reasons) > 1:
        narrative += ", and " + reasons[-1]
    else:
        narrative = "This alert was triggered primarily due to " + reasons[0]
    
    return narrative + "."

def get_threat_stage(row):
    """Classifies the anomaly into a cyber-attack stage."""
    if row.get("unique_src_ips", 0) > 3 or row.get("network_conn_1h", 0) > 50:
        return "Reconnaissance"
    if row.get("login_fail_ratio", 0) > 0.5 or row.get("failed_logins", 0) > 5:
        return "Initial Access / Brute Force"
    if row.get("process_starts", 0) > 20 or row.get("file_changes", 0) > 10:
        return "Execution / Persistence"
    return "Lateral Movement / Discovery"

explanations = []
narratives = []
threat_stages = []

for i in range(len(test_df)):
    row = test_df.iloc[i]
    reason = []
    if rf_pred[i] == 1:
        reason.append("Ensemble flagged")
    if iso_pred[i] == 1:
        reason.append("Isolation Forest flagged")
    
    top_f = top_features[i] if i < len(top_features) else ""
    explanations.append(" | ".join(reason) if reason else "No alert")
    
    if (rf_pred[i] == 1 or iso_pred[i] == 1):
        narratives.append(generate_narrative(row, top_f))
        threat_stages.append(get_threat_stage(row))
    else:
        narratives.append("No anomaly detected.")
        threat_stages.append("Normal")

out = pd.DataFrame({
    "timestamp": test_df["timestamp"],
    "host_id": test_df["host_id"],
    "failed_logins": test_df["failed_logins"],
    "successful_logins": test_df["successful_logins"],
    "process_starts": test_df["process_starts"],
    "file_changes": test_df["file_changes"],
    "network_connections": test_df["network_connections"],
    "unique_src_ips": test_df["unique_src_ips"],
    "unique_users": test_df.get("unique_users", 0),
    "login_fail_ratio": test_df.get("login_fail_ratio", 0),
    "failed_logins_1h": test_df.get("failed_logins_1h", 0),
    "network_conn_1h": test_df.get("network_conn_1h", 0),
    "ti_hits": test_df.get("ti_hits", pd.Series([0]*len(test_df))).values,
    "rf_score": rf_prob,
    "rf_anomaly": rf_pred,
    "iso_score": iso_score,
    "iso_anomaly": iso_pred,
})

# Normalize Isolation Forest scores to 0-1 probability (higher = anomaly)
iso_prob = (iso_score.max() - iso_score) / (iso_score.max() - iso_score.min() + 1e-8)

out["alert_confidence"] = np.clip(0.6 * rf_prob + 0.4 * iso_prob, 0, 1)
out["mitre_attack"] = test_df.apply(mitre_map, axis=1)
out["threat_stage"] = threat_stages
out["alert_explanation"] = explanations
out["narrative_explanation"] = narratives

out.to_csv("results/xai_explained_alerts.csv", index=False)
print("Saved results/xai_explained_alerts.csv with narrative explanations.")
