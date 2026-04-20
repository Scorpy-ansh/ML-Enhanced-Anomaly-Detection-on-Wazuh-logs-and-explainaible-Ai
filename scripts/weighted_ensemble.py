import os
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, precision_recall_curve, average_precision_score

os.makedirs("results", exist_ok=True)

y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

rf_tr = pd.read_csv("results/rf_prob_train.csv")["rf_prob_train"].values if os.path.exists("results/rf_prob_train.csv") else None
rf_te = pd.read_csv("results/rf_prob_test.csv")["rf_prob_test"].values if os.path.exists("results/rf_prob_test.csv") else None

lin_tr = pd.read_csv("results/linear_oof_train.csv") if os.path.exists("results/linear_oof_train.csv") else None
lin_te = pd.read_csv("results/linear_test.csv") if os.path.exists("results/linear_test.csv") else None

xgb_tr = pd.read_csv("results/xgb_prob_train.csv")["xgb_prob_train"].values if os.path.exists("results/xgb_prob_train.csv") else None
xgb_te = pd.read_csv("results/xgb_prob_test.csv")["xgb_prob_test"].values if os.path.exists("results/xgb_prob_test.csv") else None

iso_tr_path = "results/isolation_forest_train.csv"
iso_te_path = "results/isolation_forest_test.csv"
if os.path.exists(iso_tr_path):
    iso_tr_df = pd.read_csv(iso_tr_path)
    iso_tr = iso_tr_df["iso_score"].values
else:
    iso_tr = np.zeros_like(y_train, dtype=float)
if os.path.exists(iso_te_path):
    iso_te_df = pd.read_csv(iso_te_path)
    iso_te = iso_te_df["iso_score"].values
else:
    iso_te = np.zeros_like(y_test, dtype=float)

def if_to_prob(train_scores, scores):
    if train_scores is None or len(train_scores) == 0:
        return np.zeros_like(scores, dtype=float)
    lo, hi = np.percentile(train_scores, [2, 98])
    probs = (hi - scores) / (hi - lo + 1e-8)
    return np.clip(probs, 0, 1)

iso_prob_tr = if_to_prob(iso_tr, iso_tr)
iso_prob_te = if_to_prob(iso_tr, iso_te)

names = []
probs_tr = []
probs_te = []
if rf_tr is not None:
    names.append("rf"); probs_tr.append(rf_tr); probs_te.append(rf_te)
if lin_tr is not None:
    names.append("lr"); probs_tr.append(lin_tr["lr_prob_train"].values); probs_te.append(lin_te["lr_prob_test"].values)
    names.append("svm"); probs_tr.append(lin_tr["svm_prob_train"].values); probs_te.append(lin_te["svm_prob_test"].values)
if xgb_tr is not None:
    names.append("xgb"); probs_tr.append(xgb_tr); probs_te.append(xgb_te)
names.append("if"); probs_tr.append(iso_prob_tr); probs_te.append(iso_prob_te)

P_tr = np.vstack(probs_tr).T
P_te = np.vstack(probs_te).T

# data-driven weights using Precision on training
precisions = []
for i in range(P_tr.shape[1]):
    try:
        thr = 0.5
        pred = (P_tr[:, i] >= thr).astype(int)
        p = precision_score(y_train, pred, zero_division=0)
    except Exception:
        p = 0.0
    precisions.append(p)
precisions = np.array(precisions)

# downweight very weak models (e.g., if precision < 0.4)
precisions = np.where(precisions < 0.4, precisions * 0.1, precisions)

if precisions.sum() == 0:
    weights = np.ones_like(precisions) / len(precisions)
else:
    weights = precisions / precisions.sum()

score_tr = P_tr.dot(weights)
score_te = P_te.dot(weights)

# choose threshold targeting low FPR on training, maximize F1 under the FPR cap
# Stricter target FPR for professional security monitoring
TARGET_FPR = 0.005 
thr_candidates = np.unique(np.quantile(score_tr, np.linspace(0.1, 0.999, 100)))
best_thr = 0.5
best_f1 = -1.0
for thr in thr_candidates:
    pred = (score_tr >= thr).astype(int)
    cm = confusion_matrix(y_train, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    if fpr <= TARGET_FPR:
        f1 = f1_score(y_train, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

pred_te = (score_te >= best_thr).astype(int)
precision = precision_score(y_test, pred_te, zero_division=0)
recall = recall_score(y_test, pred_te, zero_division=0)
f1 = f1_score(y_test, pred_te, zero_division=0)
tn, fp, fn, tp = confusion_matrix(y_test, pred_te).ravel()
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
roc = roc_auc_score(y_test, score_te)

out = pd.DataFrame([{
    "Model": "WeightedEnsemble",
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "FPR": fpr,
    "ROC_AUC": roc,
    "Threshold": best_thr
}])
out.to_csv("results/weighted_ensemble_results.csv", index=False)
pd.DataFrame({"ensemble_score": score_te, "ensemble_pred": pred_te}).to_csv("results/weighted_ensemble_predictions.csv", index=False)
print(out)
