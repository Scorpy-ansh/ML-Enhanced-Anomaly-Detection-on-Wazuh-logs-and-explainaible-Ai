import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

os.makedirs("results", exist_ok=True)

X_train_df = pd.read_csv("data/X_train.csv")
X_test_df = pd.read_csv("data/X_test.csv")
y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

label_cols = ["failed_logins","network_connections","file_changes","unique_src_ips"]
exclude = [c for c in label_cols if c in X_train_df.columns]
if exclude:
    X_train_df = X_train_df.drop(columns=exclude)
    X_test_df = X_test_df.drop(columns=exclude)

X_train = X_train_df.values
X_test = X_test_df.values

kf = KFold(n_splits=5, shuffle=False)
oof_rf = np.zeros(len(X_train))
oof_if = np.zeros(len(X_train))
test_rf = np.zeros(len(X_test))
test_if = np.zeros(len(X_test))

for train_idx, val_idx in kf.split(X_train):
    Xt, Xv = X_train[train_idx], X_train[val_idx]
    yt, yv = y_train[train_idx], y_train[val_idx]

    rf = RandomForestClassifier(
        n_estimators=250, n_jobs=-1, class_weight="balanced", random_state=42
    )
    rf.fit(Xt, yt)
    oof_rf[val_idx] = rf.predict_proba(Xv)[:, 1]
    test_rf += rf.predict_proba(X_test)[:, 1] / kf.get_n_splits()

    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
    iso.fit(Xt)
    oof_if[val_idx] = iso.decision_function(Xv)
    test_if += iso.decision_function(X_test) / kf.get_n_splits()

meta_X_train = np.vstack([oof_rf, oof_if]).T
meta_X_test = np.vstack([test_rf, test_if]).T

meta = LogisticRegression(max_iter=1000, class_weight="balanced")
meta.fit(meta_X_train, y_train)
meta_prob_test = meta.predict_proba(meta_X_test)[:, 1]
meta_pred_test = (meta_prob_test >= 0.5).astype(int)

def evaluate(y_true, y_pred, y_prob):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = roc_auc_score(y_true, y_prob)
    return precision, recall, f1, fpr, roc

precision, recall, f1, fpr, roc = evaluate(y_test, meta_pred_test, meta_prob_test)
pd.DataFrame([{
    "Model": "StackingMeta(LR|RF+IF)",
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "FPR": fpr,
    "ROC_AUC": roc
}]).to_csv("results/stacking_results.csv", index=False)

pd.DataFrame({"rf_oof": oof_rf, "if_oof": oof_if}).to_csv("results/meta_oof_train.csv", index=False)
pd.DataFrame({"rf_test": test_rf, "if_test": test_if, "meta_prob": meta_prob_test, "meta_pred": meta_pred_test}).to_csv("results/meta_test_predictions.csv", index=False)

print("Stacking meta results saved")
