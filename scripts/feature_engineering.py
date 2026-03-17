import pandas as pd

df = pd.read_csv("data/clean_wazuh_logs.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp")

df = df.set_index("timestamp")

window = "5min"

features = []

for host, group in df.groupby("host_id"):

    window_data = group.resample(window)

    feature_df = pd.DataFrame()

    feature_df["host_id"] = host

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

    features.append(feature_df)

feature_table = pd.concat(features)

feature_table = feature_table.fillna(0)

feature_table.to_csv("data/behavior_features.csv")

print("Feature table created")
print(feature_table.head())