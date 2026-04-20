import pandas as pd
import os

# Load dataset
df = pd.read_csv("data/wazuh_logs_dataset.csv")

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Remove duplicate logs
df = df.drop_duplicates()

# Fill missing values
df = df.fillna("unknown")

# Sort logs by time
df = df.sort_values("timestamp")

ti_path = "data/threat_intel_ips.csv"
if os.path.exists(ti_path):
    ti_df = pd.read_csv(ti_path)
    ti_col = "ip" if "ip" in ti_df.columns else ti_df.columns[0]
    ti_set = set(str(x).strip() for x in ti_df[ti_col].dropna().unique())
    src_col = "src_ip" if "src_ip" in df.columns else None
    dst_col = "dst_ip" if "dst_ip" in df.columns else None
    if src_col or dst_col:
        hits = []
        for _, row in df.iterrows():
            src_hit = str(row[src_col]).strip() in ti_set if src_col else False
            dst_hit = str(row[dst_col]).strip() in ti_set if dst_col else False
            hits.append(1 if (src_hit or dst_hit) else 0)
        df["ti_hit"] = hits
    else:
        df["ti_hit"] = 0
else:
    df["ti_hit"] = 0

# Save cleaned dataset
df.to_csv("data/clean_wazuh_logs.csv", index=False)

print("Cleaning completed")
print("Total logs:", len(df))
