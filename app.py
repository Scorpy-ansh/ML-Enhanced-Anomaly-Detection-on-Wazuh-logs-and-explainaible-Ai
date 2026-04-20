import os
import io
import zipfile
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

st.set_page_config(page_title="Wazuh ML Anomaly Dashboard", layout="wide")

alerts_path = "results/xai_explained_alerts.csv"
if not os.path.exists(alerts_path):
    st.error("Run the pipeline to generate results/xai_explained_alerts.csv")
    st.stop()

df = pd.read_csv(alerts_path, parse_dates=["timestamp"])
df["date"] = df["timestamp"].dt.date
# robust typing for anomaly flags
for _c in ["rf_anomaly", "iso_anomaly"]:
    if _c in df.columns:
        df[_c] = pd.to_numeric(df[_c], errors="coerce").fillna(0).astype(int)

st.title("ML-Enhanced Anomaly Detection on Wazuh")

with st.expander("🚀 Project Overview & How to Use", expanded=True):
    st.markdown("""
    This dashboard presents an **AI-Driven Anomaly Detection System** integrated with Wazuh logs. It uses a **Weighted Ensemble** of 5+ models (XGBoost, LSTM, etc.) to detect cyber threats with high precision.
    
    ### 🛠️ How to use:
    1. **Filter Data**: Use the sidebar to select a specific **Date range** or **Host**.
    2. **Adjust Sensitivity**: Use the **Min confidence** slider. Higher values (e.g., 0.8+) reduce False Positives (noise), while lower values catch more subtle anomalies.
    3. **Analyze Alerts**: The **Alerts** tab shows a timeline of events. Red lines indicate detected anomalies.
    4. **Inspect Quality**: The **Plots** tab shows scientific metrics like ROC/PR curves (closer to the top-right is better!).
    5. **Explain AI**: Click 'Open' in the Alerts table or go to the **Explainability** tab to see *why* the AI flagged a specific event.
    """)

qp = st.query_params
raw_exp = qp.get("exp_row", "0")
if isinstance(raw_exp, (list, tuple)):
    raw_exp = raw_exp[0] if raw_exp else "0"
try:
    default_exp_row = int(str(raw_exp)) if len(df) else 0
except Exception:
    default_exp_row = 0

with st.sidebar:
    st.header("Filters")
    
    st.write("---")
    date_min = df["date"].min()
    date_max = df["date"].max()
    dr = st.date_input("Date range", (date_min, date_max))
    host = st.multiselect("Hosts", sorted(df["host_id"].unique().tolist()))
    conf_thr = st.slider("Min confidence", 0.0, 1.0, 0.5, 0.05)
    only_alerts = st.checkbox("Only anomalies", value=True)

mask = pd.Series([True] * len(df))
if isinstance(dr, (list, tuple)) and len(dr) == 2:
    mask &= (df["timestamp"].dt.date >= dr[0]) & (df["timestamp"].dt.date <= dr[1])
elif isinstance(dr, (list, tuple)) and len(dr) == 1:
    mask &= (df["timestamp"].dt.date == dr[0])

if host:
    mask &= df["host_id"].isin(host)
mask &= df["alert_confidence"] >= conf_thr
if only_alerts:
    mask &= (df["rf_anomaly"] == 1) | (df.get("iso_anomaly", 0) == 1)

view = df[mask].copy().reset_index(drop=True)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Events", len(view))
with c2:
    st.metric("Hosts", view["host_id"].nunique() if len(view) else 0)
with c3:
    st.metric("Avg Confidence", f"{view['alert_confidence'].mean():.2%}" if len(view) else "0.00%")
with c4:
    st.metric("TI Hits", int(view.get("ti_hits", pd.Series([0]*len(view))).sum()) if len(view) else 0)
with c5:
    risk = (view["alert_confidence"].max() * 100) if len(view) else 0
    st.metric("Host Risk Score", f"{risk:.1f}%", delta="-Low" if risk < 30 else ("+High" if risk > 70 else "+Medium"), delta_color="inverse")


# --- MITRE ATT&CK HEATMAP (Enhanced with Colors & Hover) ---
st.write("### 🗺️ MITRE ATT&CK Technique Distribution")
# Only render if date range is fully selected
if isinstance(dr, (list, tuple)) and len(dr) == 2:
    if not view.empty and "mitre_attack" in view.columns:
        # Explode the | separated techniques for accurate counting
        mitre_series = view["mitre_attack"].str.split(" | ").explode()
        # Filter out 'Normal Behavior' or 'Suspicious Behavior' for the chart
        mitre_series = mitre_series[~mitre_series.isin(["Normal Behavior", "Suspicious Behavior"])]
        mitre_counts = mitre_series.value_counts().reset_index()
        mitre_counts.columns = ["Technique", "Count"]
        
        if not mitre_counts.empty:
            # Use Altair for a beautiful multi-color bar chart with hover tooltips
            chart = alt.Chart(mitre_counts).mark_bar().encode(
                x=alt.X("Count:Q", title="Number of Occurrences"),
                y=alt.Y("Technique:N", sort='-x', title="Technique"),
                color=alt.Color("Technique:N", scale=alt.Scale(scheme='tableau20'), legend=None),
                tooltip=["Technique", "Count"]
            ).properties(height=400, title="Top Detected MITRE Techniques").interactive()
            
            st.altair_chart(chart, use_container_width=True)
            st.caption("💡 **Tip:** Hover over the bars to see exact counts for each technique.")
        else:
            st.info("No specific MITRE techniques detected in the current filtered view.")
    else:
        st.info("No anomalies available for current filters.")
else:
    st.info("Please select a complete date range (Start and End) to see the technique distribution.")

st.write("---")
st.write("### 📊 Dataset Exploration")

tab1, tab2, tab3 = st.tabs(["Alerts", "Plots", "Explainability"])

with tab1:
    st.subheader("Alerts")
    if len(view) == 0:
        st.info("No rows for the selected filters.")
    else:
        bucket_choice = st.selectbox("Time bucket", ["15min","30min","1H","6H"], index=2)
        show_rate = st.checkbox("Show anomaly rate", value=False)

        anom_mask = pd.Series([False]*len(view), index=view.index)
        if "rf_anomaly" in view.columns:
            anom_mask = anom_mask | (view["rf_anomaly"] == 1)
        if "iso_anomaly" in view.columns:
            anom_mask = anom_mask | (view["iso_anomaly"] == 1)

        bucket = pd.to_datetime(view["timestamp"]).dt.floor(bucket_choice)
        time_df = pd.DataFrame({
            "bucket": bucket,
            "is_anom": anom_mask.values,
            "alert_confidence": view.get("alert_confidence", pd.Series([0]*len(view))).values
        })
        time_grp = time_df.groupby("bucket").agg(
            events=("is_anom", "size"),
            anomalies=("is_anom", "sum"),
            avg_conf=("alert_confidence", "mean")
        ).reset_index()
        time_grp["anomaly_rate"] = time_grp["anomalies"] / time_grp["events"]

        st.caption(f"Alerts over time ({bucket_choice})")
        if len(time_grp):
            base = alt.Chart(time_grp).encode(x=alt.X("bucket:T", title="Time"))
            if show_rate:
                rate = base.mark_line(color="#d62728").encode(y=alt.Y("anomaly_rate:Q", title="Anomaly rate"), tooltip=["bucket","events","anomalies","anomaly_rate"])
                st.altair_chart(rate.properties(height=250), use_container_width=True)
            else:
                line1 = base.mark_line(color="#1f77b4").encode(y=alt.Y("events:Q", title="Events"), tooltip=["bucket","events","anomalies","anomaly_rate"])
                line2 = base.mark_line(color="#d62728").encode(y=alt.Y("anomalies:Q", title="Anomalies"))
                st.altair_chart(alt.layer(line1, line2).resolve_scale(y="independent").properties(height=250), use_container_width=True)
        else:
            st.info("No time data to plot")

        st.caption("Per-host summary")
        host_col = "host_id" if "host_id" in view.columns else None
        if host_col:
            hs = view.copy()
            hs["is_anom"] = anom_mask.values
            hs[host_col] = hs[host_col].astype(str)
            host_summary = hs.groupby(host_col).agg(
                events=("timestamp","size"),
                anomalies=("is_anom","sum"),
                avg_conf=("alert_confidence","mean")
            ).reset_index()
            host_summary["anomaly_rate"] = (host_summary["anomalies"] / host_summary["events"]).round(4)
            host_summary = host_summary.sort_values(["anomalies","events"], ascending=[False, False])
            st.dataframe(host_summary, use_container_width=True)
        else:
            st.info("host_id column not available")

    table = view.copy()
    table = table.sort_values(["timestamp","alert_confidence"], ascending=[True, False]).reset_index(drop=True)
    table["row_index"] = table.index
    table["open"] = table["row_index"].apply(lambda i: f"?exp_row={int(i)}&open=explain")
    cols = ["row_index","timestamp","host_id","alert_confidence","mitre_attack","rf_anomaly","iso_anomaly","rf_score","iso_score","failed_logins","failed_logins_1h","login_fail_ratio","network_connections","network_conn_1h","unique_src_ips","unique_users","ti_hits","alert_explanation","open"]
    cols = [c for c in cols if c in table.columns]
    try:
        st.dataframe(
            table[cols],
            use_container_width=True,
            column_config={
                "open": st.column_config.LinkColumn("Explain", help="Open this row in Explainability tab", display_text="Open")
            }
        )
    except Exception:
        st.dataframe(table[cols], use_container_width=True)

    if len(table):
        csv_buf = io.StringIO()
        table[cols].to_csv(csv_buf, index=False)
        st.download_button("Download filtered alerts (CSV)", data=csv_buf.getvalue(), file_name="filtered_alerts.csv", mime="text/csv")

with tab2:
    st.subheader("📊 Model Evaluation & Quality Diagnostics")
    st.markdown("""
    **Understanding Scientific Plots:**
    - **ROC Curve**: Measures how well the model distinguishes between normal activity and attacks. A curve hugging the top-left corner indicates near-perfect detection.
    - **PR Curve**: Precision-Recall curve shows the trade-off between being accurate (Precision) and catching all threats (Recall).
    - **Feature Importance**: Shows which behaviors (like failed logins) the AI relies on most for its decisions.
    """)
    pdir = "results/plots"
    if not os.path.exists(pdir):
        st.warning("Run: python scripts/visualize_evaluation.py to generate plots")
    else:
        c1, c2 = st.columns(2)
        with c1:
            if os.path.exists(os.path.join(pdir, "roc_curve_all.png")):
                st.image(os.path.join(pdir, "roc_curve_all.png"), caption="ROC Curve (All Models)", use_column_width=True)
            if os.path.exists(os.path.join(pdir, "feature_importance_randomforest.png")):
                st.image(os.path.join(pdir, "feature_importance_randomforest.png"), caption="Top Features - RandomForest", use_column_width=True)
        with c2:
            if os.path.exists(os.path.join(pdir, "pr_curve_all.png")):
                st.image(os.path.join(pdir, "pr_curve_all.png"), caption="Precision-Recall Curve (All Models)", use_column_width=True)
            if os.path.exists(os.path.join(pdir, "feature_importance_xgboost.png")):
                st.image(os.path.join(pdir, "feature_importance_xgboost.png"), caption="Top Features - XGBoost", use_column_width=True)
        st.subheader("🤖 Deep Learning (LSTM/GRU)")
        st.info("These models look at **sequences** of events over time, making them excellent at detecting 'slow and low' attacks.")
        d1, d2 = st.columns(2)
        with d1:
            if os.path.exists(os.path.join(pdir, "lstm_roc.png")):
                st.image(os.path.join(pdir, "lstm_roc.png"), caption="LSTM ROC", use_column_width=True)
            if os.path.exists(os.path.join(pdir, "lstm_pr.png")):
                st.image(os.path.join(pdir, "lstm_pr.png"), caption="LSTM PR", use_column_width=True)
        with d2:
            if os.path.exists(os.path.join(pdir, "gru_roc.png")):
                st.image(os.path.join(pdir, "gru_roc.png"), caption="GRU ROC", use_column_width=True)
            if os.path.exists(os.path.join(pdir, "gru_pr.png")):
                st.image(os.path.join(pdir, "gru_pr.png"), caption="GRU PR", use_column_width=True)
        st.subheader("Ensemble Diagnostics")
        c3, c4 = st.columns(2)
        with c3:
            if os.path.exists(os.path.join(pdir, "confusion_matrix_weighted_ensemble.png")):
                st.image(os.path.join(pdir, "confusion_matrix_weighted_ensemble.png"), caption="Confusion Matrix - Weighted Ensemble", use_column_width=True)
        with c4:
            if os.path.exists(os.path.join(pdir, "threshold_vs_metrics_ensemble.png")):
                st.image(os.path.join(pdir, "threshold_vs_metrics_ensemble.png"), caption="Threshold vs Precision/Recall/F1 - Ensemble", use_column_width=True)
        files = [f for f in os.listdir(pdir) if f.endswith(".png")]
        if files:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for fn in files:
                    path = os.path.join(pdir, fn)
                    zf.write(path, arcname=fn)
            buf.seek(0)
            st.download_button("Download all plots (zip)", data=buf, file_name="evaluation_plots.zip", mime="application/zip")

with tab3:
    st.subheader("🔍 Explainable AI (XAI) - The 'Why'")
    st.markdown("""
    **What is XAI?**
    Machine learning models are often 'black boxes'. Explainable AI helps us understand the **reasoning** behind a specific alert.
    
    - **SHAP (Global Importance)**: Uses a game-theoretic approach to show how much each feature contributed to the final probability score.
    - **LIME (Local Reason)**: Perturbs the data around a specific alert to create a simple, local linear model that mimics the complex AI's behavior for *that exact event*.
    
    ### 🛡️ Common Cyber Threat Terms:
    - **T1110 - Brute Force**: An attempt to gain access to a system by systematically trying all possible passwords until the correct one is found.
    - **T1110.001 - Password Guessing**: A sub-technique of brute force where an attacker tries commonly used passwords against a specific account.
    - **T1110.003 - Password Spraying**: An attacker tries a few common passwords against many different accounts to avoid account lockout.
    - **T1046 - Network Service Discovery**: Attempting to list all active services and open ports on a network to find vulnerable entry points.
    - **T1078 - Valid Accounts (Account Discovery)**: Occurs when many different usernames are seen logging into a host, suggesting an attacker is scanning for legitimate credentials.
    - **T1083 - File and Directory Discovery**: An attacker searching the system for sensitive files, databases, or configuration folders.
    - **T1016 - System Network Configuration Discovery**: Gathering details about the host's IP address, DNS, and routing tables to plan further movement.
    - **T1018 - Remote System Discovery**: Scanning the local network to find other live computers to attack.
    - **T1059 - Command and Scripting Interpreter**: The use of tools like PowerShell, Bash, or Python to execute malicious code on the host.
    - **T1053 - Scheduled Task/Job**: Creating automated tasks that run at specific times to ensure the attacker stays in the system after a reboot.
    - **T1566 - Phishing**: Using deceptive emails or messages to trick users into providing credentials or running malware.
    - **T1021 - Remote Services (Lateral Movement)**: Moving from one compromised computer to another within the same network.
    - **T1583 - Acquire Infrastructure**: Setting up malicious servers or IPs to control the attack from outside.
    """)
    lime_path = "results/lime_explanations.csv"
    has_lime = os.path.exists(lime_path)
    if has_lime:
        lime_df = pd.read_csv(lime_path)
    idx_max = len(df) - 1
    if idx_max >= 0:
        start_val = min(max(default_exp_row, 0), idx_max)
        
        # Dual-input for row selection: Number Input + Slider
        c1, c2 = st.columns([1, 3])
        with c1:
            row_idx_input = st.number_input("Enter Row Index", 0, idx_max, start_val, help="Directly jump to a row index")
        with c2:
            row_idx = st.slider("Or use the slider to browse", 0, idx_max, row_idx_input)
            
        row = df.iloc[row_idx]
        st.write("---")
        st.write("### 🕵️ Row Analysis")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Timestamp", str(row["timestamp"]))
        with c2:
            st.metric("AI Confidence", f"{float(row.get('alert_confidence', 0)):.2%}")
        with c3:
            st.metric("Threat Stage", str(row.get("threat_stage", "Normal")))

        st.markdown(f"#### 🤖 AI Analyst Narrative")
        st.success(f"**Explanation:** {str(row.get('narrative_explanation', 'No detailed narrative available.'))}")
        
        st.info(f"**MITRE Techniques:** {str(row.get('mitre_attack', ''))}")
        st.caption(f"**Technical Flags:** {str(row.get('alert_explanation',''))}")
        if has_lime:
            match = lime_df[lime_df["row_index"] == row_idx]
            if not match.empty:
                st.success(f"**LIME Text Explanation:** {str(match.iloc[0]['explanation'])}")
            else:
                st.info("No LIME entry for this specific row (generated for high-confidence alerts only).")

        # --- ACTIVE LEARNING FEEDBACK (World-Class Innovation) ---
        st.write("---")
        st.write("### 🧠 Analyst Feedback (Active Learning)")
        with st.form(key=f"feedback_form_{row_idx}"):
            feedback_val = st.radio("Is this detection correct?", ["True Positive", "False Positive", "Normal (No Anomaly)"], index=0 if float(row.get("alert_confidence", 0)) > 0.5 else 2)
            comment = st.text_input("Comments", "")
            submit_button = st.form_submit_button(label="Submit Feedback")
            
            if submit_button:
                feedback_file = "data/analyst_feedback.csv"
                new_feedback = pd.DataFrame([{
                    "timestamp": pd.Timestamp.now(),
                    "row_index": row_idx,
                    "original_confidence": row.get("alert_confidence", 0),
                    "feedback": feedback_val,
                    "comment": comment,
                    "host_id": row["host_id"]
                }])
                if os.path.exists(feedback_file):
                    feedback_df = pd.read_csv(feedback_file)
                    feedback_df = pd.concat([feedback_df, new_feedback], ignore_index=True)
                else:
                    feedback_df = new_feedback
                feedback_df.to_csv(feedback_file, index=False)
                st.success("Feedback saved! This will be used to refine future models.")

st.caption("Powered by XGBoost, RandomForest, IsolationForest, and SHAP explanations")
