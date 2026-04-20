import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

rfPath = "models/random_forest.joblib"
xTestPath = "data/X_test.csv"

if not os.path.exists(rfPath) or not os.path.exists(xTestPath):
    print("Required model or data files missing.")
    exit(1)

rf = joblib.load(rfPath)
X_test_full = pd.read_csv(xTestPath)
feat_list_path = "results/supervised_feature_list.txt"

if os.path.exists(feat_list_path):
    with open(feat_list_path, "r", encoding="utf-8") as f:
        cols = [line.strip() for line in f if line.strip()]
    cols = [c for c in cols if c in X_test_full.columns]
    X_test = X_test_full[cols]
else:
    X_test = X_test_full
    cols = list(X_test.columns)

print("Calculating SHAP values...")
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test.values)

# Depending on the version of shap/sklearn, shap_values might be a list (for binary classification) or an array
if isinstance(shap_values, list):
    shap_values = shap_values[1] # get positive class

os.makedirs("results/plots", exist_ok=True)

print("Generating Beeswarm plot...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=cols, show=False)
plt.tight_layout()
plt.savefig("results/plots/shap_summary_plot_beeswarm.png", bbox_inches='tight', dpi=150)
plt.close()

print("Generating Bar plot...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=cols, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("results/plots/shap_summary_plot_bar.png", bbox_inches='tight', dpi=150)
plt.close()

print("Success! Saved SHAP summary plots to results/plots/")
