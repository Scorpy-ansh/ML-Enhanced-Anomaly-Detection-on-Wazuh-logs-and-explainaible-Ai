import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay

os.makedirs("results/plots", exist_ok=True)

y_test = pd.read_csv("data/y_test.csv").values.ravel()

models = {}

if os.path.exists("results/rf_prob_test.csv"):
    models["RandomForest"] = pd.read_csv("results/rf_prob_test.csv")["rf_prob_test"].values

if os.path.exists("results/linear_test.csv"):
    df = pd.read_csv("results/linear_test.csv")
    if "lr_prob_test" in df:
        models["LogisticRegression"] = df["lr_prob_test"].values
    if "svm_prob_test" in df:
        models["SVM"] = df["svm_prob_test"].values

if os.path.exists("results/xgb_prob_test.csv"):
    models["XGBoost"] = pd.read_csv("results/xgb_prob_test.csv")["xgb_prob_test"].values

ens_score = None
ens_thr = 0.5
if os.path.exists("results/weighted_ensemble_predictions.csv"):
    ens_df = pd.read_csv("results/weighted_ensemble_predictions.csv")
    ens_score = ens_df["ensemble_score"].values
    models["WeightedEnsemble"] = ens_score
if os.path.exists("results/weighted_ensemble_results.csv"):
    thr_df = pd.read_csv("results/weighted_ensemble_results.csv")
    if "Threshold" in thr_df.columns:
        ens_thr = float(thr_df["Threshold"].iloc[0])

plt.figure(figsize=(8,6))
for name, prob in models.items():
    if prob is None or np.unique(prob).size <= 1:
        continue
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
plt.plot([0,1], [0,1], "k--", linewidth=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (All Models)")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/roc_curve_all.png", dpi=150)
plt.close()

plt.figure(figsize=(8,6))
for name, prob in models.items():
    if prob is None or np.unique(prob).size <= 1:
        continue
    precision, recall, _ = precision_recall_curve(y_test, prob)
    ap = average_precision_score(y_test, prob)
    plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (All Models)")
plt.legend(loc="best")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/pr_curve_all.png", dpi=150)
plt.close()

if ens_score is not None:
    y_pred = (ens_score >= ens_thr).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(2), yticks=np.arange(2),
           xticklabels=["Normal","Anomaly"], yticklabels=["Normal","Anomaly"],
           xlabel="Predicted", ylabel="True", title=f"Confusion Matrix (WeightedEnsemble, thr={ens_thr:.3f})")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    fig.savefig("results/plots/confusion_matrix_weighted_ensemble.png", dpi=150)
    plt.close(fig)

if os.path.exists("results/feature_importance.csv"):
    imp = pd.read_csv("results/feature_importance.csv")
    for model_name in ["RandomForest","XGBoost"]:
        sub = imp[imp["Model"] == model_name]
        if sub.empty:
            continue
        top = sub.sort_values("Importance", ascending=False).head(15)
        plt.figure(figsize=(8,6))
        plt.barh(top["Feature"][::-1], top["Importance"][::-1])
        plt.title(f"Top Features - {model_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        fn = f"results/plots/feature_importance_{model_name.lower()}.png"
        plt.savefig(fn, dpi=150)
        plt.close()

if ens_score is not None:
    thr_grid = np.quantile(ens_score, np.linspace(0.5, 0.99, 50))
    pr_list, rec_list, f1_list, thr_list = [], [], [], []
    for thr in thr_grid:
        pred = (ens_score >= thr).astype(int)
        from sklearn.metrics import precision_score, recall_score, f1_score
        pr = precision_score(y_test, pred, zero_division=0)
        rc = recall_score(y_test, pred, zero_division=0)
        f1 = f1_score(y_test, pred, zero_division=0)
        pr_list.append(pr); rec_list.append(rc); f1_list.append(f1); thr_list.append(thr)
    plt.figure(figsize=(8,6))
    plt.plot(thr_list, pr_list, label="Precision")
    plt.plot(thr_list, rec_list, label="Recall")
    plt.plot(thr_list, f1_list, label="F1")
    plt.axvline(ens_thr, color="k", linestyle="--", label=f"Chosen thr={ens_thr:.3f}")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Ensemble Threshold vs Precision/Recall/F1")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/plots/threshold_vs_metrics_ensemble.png", dpi=150)
    plt.close()

print("Saved plots to results/plots/")
