import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

os.makedirs("results", exist_ok=True)

y_test = pd.read_csv("data/y_test.csv").values.ravel()
rows = []

def add_row(name, y_true, y_prob=None, y_pred=None):
    if y_pred is None and y_prob is not None:
        y_pred = (y_prob >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    rows.append([name, acc, prec, rec, f1, fpr, roc, tp, fp, tn, fn])

if os.path.exists("results/rf_prob_test.csv"):
    prob = pd.read_csv("results/rf_prob_test.csv")["rf_prob_test"].values
    add_row("RandomForest", y_test, y_prob=prob)

if os.path.exists("results/linear_test.csv"):
    df = pd.read_csv("results/linear_test.csv")
    if "lr_prob_test" in df:
        add_row("LogisticRegression", y_test, y_prob=df["lr_prob_test"].values)
    if "svm_prob_test" in df:
        add_row("SVM", y_test, y_prob=df["svm_prob_test"].values)

if os.path.exists("results/xgb_prob_test.csv"):
    prob = pd.read_csv("results/xgb_prob_test.csv")["xgb_prob_test"].values
    add_row("XGBoost", y_test, y_prob=prob)

if os.path.exists("results/isolation_forest_test.csv"):
    iso = pd.read_csv("results/isolation_forest_test.csv")
    add_row("IsolationForest", y_test, y_prob=None, y_pred=iso["iso_anomaly"].values)

if os.path.exists("results/weighted_ensemble_predictions.csv"):
    ens = pd.read_csv("results/weighted_ensemble_predictions.csv")
    add_row("WeightedEnsemble", y_test, y_prob=ens["ensemble_score"].values, y_pred=ens["ensemble_pred"].values)

if os.path.exists("results/meta_test_predictions.csv"):
    meta = pd.read_csv("results/meta_test_predictions.csv")
    add_row("StackingMeta", y_test, y_prob=meta["meta_prob"].values, y_pred=meta["meta_pred"].values)

cols = ["Model","Accuracy","Precision","Recall","F1","FPR","ROC_AUC","TP","FP","TN","FN"]
summary = pd.DataFrame(rows, columns=cols)
summary = summary.sort_values(["F1","ROC_AUC","Accuracy"], ascending=False)
summary.to_csv("results/combined_results.csv", index=False)
print(summary)
