# ML-Enhanced Anomaly Detection and Explainable AI for Wazuh Logs: Project Analysis and Paper Guide

This document provides a comprehensive analysis of the project, including its architecture, technical implementation, and a guide to the generated LaTeX paper.

## 1. Project Overview and Architecture
The project aims to enhance the **Wazuh IDS** (Intrusion Detection System) by applying machine learning (ML) and deep learning (DL) models to its logs for advanced anomaly detection. The system doesn't just rely on static rules; it learns behavioral patterns from historical data to identify novel threats.

### Workflow:
1.  **Data Collection**: Ingesting raw logs from Wazuh (System, Network, File Integrity).
2.  **Preprocessing**: Cleaning, deduplication, and integration of threat intelligence.
3.  **Feature Engineering**: Aggregating raw logs into 5-minute time-windowed behavioral features.
4.  **Anomaly Labeling**: A security-centric heuristic to identify anomalies in the absence of explicit labels.
5.  **Model Training**: Evaluating multiple classifiers (Random Forest, XGBoost, SVM, LSTM, GRU).
6.  **Ensemble & Stacking**: Combining models to improve robustness and reduce false positives.
7.  **Explainable AI (XAI)**: Using SHAP and LIME to interpret model predictions for analysts.

---

## 2. Technical Analysis & Innovations

### A. Data Preprocessing & Threat Intel (`preprocess_logs.py`)
- **Dynamic Enrichment**: The system doesn't just clean data; it enriches it. By cross-referencing logs with `threat_intel_ips.csv` in real-time, the model gains a "priors" advantage, knowing which entities are already suspect.
- **Normalization**: Ensures that features like `process_starts` and `network_connections` are on a comparable scale for models like SVM and Deep Learning.

### B. Feature Engineering: The Behavioral Engine (`feature_engineering.py`)
- **Relational Ratios (Innovation)**:
    - `ip_user_ratio`: Detects when a single user account is accessed from many IPs (Credential Stuffing).
    - `process_user_ratio`: Detects unusual automation or "living off the land" binaries (LotL) where a user account starts an abnormal number of processes.
- **Cyclic Temporal Encoding**: Uses $\sin(2\pi \cdot \text{hour}/24)$ and $\cos(2\pi \cdot \text{hour}/24)$ to ensure the model understands that 11 PM and 1 AM are temporally close.
- **Rolling Context**: 12-window (1 hour) rolling means provide a host-specific baseline, allowing the model to detect spikes relative to that host's recent activity.

### C. Advanced Modeling & Ensembles
- **XGBoost**: Optimized for security data using `scale_pos_weight` to handle the extreme class imbalance (anomalies are rare).
- **Weighted Ensemble**: Combines models using a weighted average of probabilities. This "Wisdom of the Crowd" approach achieved a **94.1% precision**.
- **Stacking Meta-Learning**: A secondary model learns which primary model (e.g., RF vs. XGBoost) is more reliable for specific types of anomalies.

### D. The Explainable AI (XAI) Module (`xai.py`)
- **SHAP (Global/Local)**: Identifies exactly which feature pushed the model toward an "Anomaly" decision.
- **LIME**: Provides a linear, human-interpretable approximation of the decision for a specific alert.
- **MITRE ATT\&CK Mapping**: Automatically classifies anomalies into tactics like *Brute Force (T1110)* or *Lateral Movement (T1021)*.
- **Narrative Generation**: Translates complex math into English sentences for SOC analysts, reducing "Alert Fatigue."

---

## 3. Paper Structure & Image Map

The generated LaTeX paper ([Paper_Latex_Code.tex](file:///c:/Users/gfxsc/Desktop/ML%20Enhanced%20Anomaly%20Detection%20And%20Explainable%20Ai/Paper_Latex_Code.tex)) follows the standard IEEE two-column format with the following sections:

### I. Introduction
- **Focus**: The problem of static rules in Wazuh and the need for ML-driven behavioral analytics.
- **Figure**: `workflow_diagram.png` (System Architecture).

### II. Literature Review
- **Focus**: Current state of ML in IDS, use of Recurrent Neural Networks (RNNs), and the rise of XAI (SHAP/LIME).

### III. Proposed Methodology
- **Focus**: Data cleaning, threat intel integration, and advanced feature engineering (Relational Ratios, Cyclic Encoding).
- **Sub-sections**: 
    - **Dataset Description**: Detailed schema and log types (50,000+ entries).
    - **Data Ingestion**: Preprocessing and threat intel hits.
    - **Behavioral Analytics**: Feature engineering innovations.
    - **ML Methodology**: Description of RF, XGBoost, and sequential models.

### IV. Performance Evaluation
- **Focus**: Quantitative results from the test set.
- **Tables**:
    - **Table I**: Core Model Performance (RF, XGBoost, Ensemble).
    - **Table II**: Sequential and Meta-Model results (LSTM, GRU, Stacking).
    - **Table III**: Feature Importance (XGBoost ranking).
    - **Table IV**: Robustness Evaluation (Adversarial noise testing).
- **Figures**: 
    - `results/plots/roc_curve_all.png` & `results/plots/pr_curve_all.png` (Metrics).
    - `results/plots/confusion_matrix_weighted_ensemble.png` (Accuracy).
    - `results/plots/shap_summary_plot_beeswarm.png` & `results/plots/feature_importance_xgboost.png` (Interpretability).
    - `dashboard_main.png` & `dashboard_analysis.png` (Final Output).

### V. Conclusion
- **Focus**: Summary of findings and the effectiveness of the explainable framework.

### VI. References
- **Focus**: Citations for Wazuh, SHAP, XGBoost, and the MITRE ATT&CK framework.

---

## 4. Final Analysis and Conclusion
The project successfully demonstrates that ML-enhanced anomaly detection is not only feasible but highly effective for modern cybersecurity. 

**Key Findings:**
- **Feature engineering is paramount**: Raw logs are not enough; temporal and behavioral context is what makes the models work.
- **Ensemble models are robust**: Combining tree-based models (XGBoost) with linear models or sequential models provides the best coverage.
- **Interpretability is mandatory**: XAI tools like SHAP bridge the gap between complex ML models and human security analysts.

This project provides a complete, publishable framework for proactive security monitoring.
