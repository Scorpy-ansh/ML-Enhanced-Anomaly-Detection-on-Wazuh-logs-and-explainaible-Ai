import pandas as pd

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

# Save cleaned dataset
df.to_csv("data/clean_wazuh_logs.csv", index=False)

print("Cleaning completed")
print("Total logs:", len(df))