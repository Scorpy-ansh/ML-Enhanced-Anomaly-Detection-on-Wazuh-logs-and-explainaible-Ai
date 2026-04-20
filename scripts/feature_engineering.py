import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

os.makedirs("data", exist_ok=True)

df = pd.read_csv("data/clean_wazuh_logs.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

# Set timestamp as index for resampling
df = df.set_index("timestamp")

window = "5min"
features = []

print("Aggregating features per host...")
for host, group in df.groupby("host_id"):
    window_data = group.resample(window)
    
    base_index = window_data.size().index
    feature_df = pd.DataFrame(index=base_index)
    
    # Core behavior features
    feature_df["failed_logins"] = window_data.apply(
        lambda x: ((x["event_type"] == "login") & (x["outcome"] == "failure")).sum()
    )
    feature_df["successful_logins"] = window_data.apply(
        lambda x: ((x["event_type"] == "login") & (x["outcome"] == "success")).sum()
    )
    feature_df["process_starts"] = window_data.apply(
        lambda x: (x["event_type"] == "process_start").sum()
    )
    feature_df["file_changes"] = window_data.apply(
        lambda x: (x["event_type"] == "file_change").sum()
    )
    feature_df["network_connections"] = window_data.apply(
        lambda x: (x["event_type"] == "network_connection").sum()
    )
    feature_df["unique_src_ips"] = window_data["src_ip"].nunique()
    feature_df["unique_users"] = window_data["username"].nunique()
    
    if "ti_hit" in group.columns:
        feature_df["ti_hits"] = window_data["ti_hit"].sum()
    else:
        feature_df["ti_hits"] = 0
        
    # Temporal features (Cyclic encoding)
    feature_df["hour"] = feature_df.index.hour
    feature_df["hour_sin"] = np.sin(2 * np.pi * feature_df["hour"] / 24)
    feature_df["hour_cos"] = np.cos(2 * np.pi * feature_df["hour"] / 24)
    feature_df["day_of_week"] = feature_df.index.dayofweek
    
    # Behavioral Ratios (Avoid divide by zero)
    feature_df["login_fail_ratio"] = feature_df["failed_logins"] / (feature_df["failed_logins"] + feature_df["successful_logins"] + 1e-6)
    
    # --- GRAPH-LITE RELATIONAL FEATURES (World-Class Innovation) ---
    # These capture the relationship between entities (Users, IPs, Processes)
    feature_df["ip_user_ratio"] = feature_df["unique_src_ips"] / (feature_df["unique_users"] + 1e-6)
    feature_df["user_ip_ratio"] = feature_df["unique_users"] / (feature_df["unique_src_ips"] + 1e-6)
    feature_df["process_user_ratio"] = feature_df["process_starts"] / (feature_df["unique_users"] + 1e-6)
    feature_df["network_user_ratio"] = feature_df["network_connections"] / (feature_df["unique_users"] + 1e-6)
    
    # Host-level rolling stats (Context)
    feature_df["failed_logins_1h"] = feature_df["failed_logins"].rolling(window=12).mean() # 12 * 5min = 1h
    feature_df["network_conn_1h"] = feature_df["network_connections"].rolling(window=12).mean()
    
    feature_df["host_id"] = str(host)
    features.append(feature_df)

feature_table = pd.concat(features)
feature_table = feature_table.fillna(0)
feature_table = feature_table.reset_index()
feature_table = feature_table.sort_values("timestamp")

# Save the full behavioral features
feature_table.to_csv("data/behavior_features.csv", index=False)

# --- ADVANCED LABELING (Security-Centric) ---
# Define anomalies based on multi-factor conditions (More realistic ground truth)
print("Generating security-centric labels...")
n = len(feature_table)
split_idx = int(n * 0.8)
train_df = feature_table.iloc[:split_idx]

# Define thresholds based on training distribution
thr = {
    "failed_logins": np.percentile(train_df["failed_logins"], 95),
    "failed_logins_extreme": np.percentile(train_df["failed_logins"], 99.5),
    "network_connections": np.percentile(train_df["network_connections"], 95),
    "network_connections_extreme": np.percentile(train_df["network_connections"], 99.5),
    "unique_src_ips": np.percentile(train_df["unique_src_ips"], 95),
    "unique_src_ips_extreme": np.percentile(train_df["unique_src_ips"], 99),
    "process_starts": np.percentile(train_df["process_starts"], 98),
    "file_changes": np.percentile(train_df["file_changes"], 98),
}

def create_labels(df_batch):
    # Condition 1: Threat Intel Hit (Strongest Signal)
    c1 = (df_batch["ti_hits"] > 0)
    # Condition 2: Extreme brute force login attempt
    c2 = (df_batch["failed_logins"] > thr["failed_logins_extreme"])
    # Condition 3: Multi-factor (Login failure + high network activity)
    c3 = (df_batch["failed_logins"] > thr["failed_logins"]) & (df_batch["network_connections"] > thr["network_connections"])
    # Condition 4: Multi-factor (Login failure + many source IPs)
    c4 = (df_batch["failed_logins"] > thr["failed_logins"]) & (df_batch["unique_src_ips"] > thr["unique_src_ips"])
    # Condition 5: Unusual Process Bursts (T1059)
    c5 = (df_batch["process_starts"] > thr["process_starts"])
    # Condition 6: Unusual File Access (T1083)
    c6 = (df_batch["file_changes"] > thr["file_changes"])
    # Condition 7: Extreme Network activity (T1021)
    c7 = (df_batch["network_connections"] > thr["network_connections_extreme"])
    # Condition 8: High unique source IPs (T1566)
    c8 = (df_batch["unique_src_ips"] > thr["unique_src_ips_extreme"])
    
    return (c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8).astype(int)

y_train = create_labels(train_df).values
y_test = create_labels(feature_table.iloc[split_idx:]).values

# --- SCALING AND EXPORT ---
X_all = feature_table.drop(columns=["timestamp", "host_id", "hour"]) # drop timestamp, id and raw hour
X_all = X_all.select_dtypes(include=["number"])

X_train_raw = X_all.iloc[:split_idx].values
X_test_raw = X_all.iloc[split_idx:].values

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

pd.DataFrame(X_train, columns=X_all.columns).to_csv("data/X_train.csv", index=False)
pd.DataFrame(X_test, columns=X_all.columns).to_csv("data/X_test.csv", index=False)
pd.DataFrame(y_train, columns=["label"]).to_csv("data/y_train.csv", index=False)
pd.DataFrame(y_test, columns=["label"]).to_csv("data/y_test.csv", index=False)

print(f"Feature table created with {X_all.shape[1]} features.")
print(f"Labels generated: Train positive rate = {y_train.mean():.4f}, Test positive rate = {y_test.mean():.4f}")
