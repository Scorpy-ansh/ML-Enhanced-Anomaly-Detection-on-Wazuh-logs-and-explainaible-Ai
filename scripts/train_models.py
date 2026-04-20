import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import joblib

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

X_train_df = pd.read_csv("data/X_train.csv")
X_test_df = pd.read_csv("data/X_test.csv")
y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

label_cols = ["failed_logins","network_connections","file_changes","unique_src_ips", "ti_hits"]
exclude = [c for c in label_cols if c in X_train_df.columns]

if exclude:
    X_train_df = X_train_df.drop(columns=exclude)
    X_test_df = X_test_df.drop(columns=exclude)
    pd.Series(X_train_df.columns).to_csv("results/supervised_feature_list.txt", index=False, header=False)

X_train = X_train_df.values
X_test = X_test_df.values

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    n_jobs=-1,
    class_weight="balanced",
    random_state=42
)
rf.fit(X_train, y_train)
rf_prob_train = rf.predict_proba(X_train)[:, 1]
rf_prob_test = rf.predict_proba(X_test)[:, 1]
rf_pred_test = (rf_prob_test >= 0.5).astype(int)

lr = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1, solver="lbfgs")
lr.fit(X_train, y_train)
lr_prob_test = lr.predict_proba(X_test)[:, 1]
lr_pred_test = (lr_prob_test >= 0.5).astype(int)
lr_prob_train = lr.predict_proba(X_train)[:, 1]

svm = SVC(kernel="rbf", probability=True, class_weight="balanced", C=1.0, gamma="scale")
svm.fit(X_train, y_train)
svm_prob_test = svm.predict_proba(X_test)[:, 1]
svm_pred_test = (svm_prob_test >= 0.5).astype(int)
svm_prob_train = svm.predict_proba(X_train)[:, 1]

if HAS_XGB:
    scale_pos = max(1.0, (len(y_train) - y_train.sum()) / max(1, y_train.sum()))
    xgb_model = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
        scale_pos_weight=scale_pos,
        tree_method="hist"
    )
    xgb_model.fit(X_train, y_train)
    xgb_prob_test = xgb_model.predict_proba(X_test)[:, 1]
    xgb_pred_test = (xgb_prob_test >= 0.5).astype(int)
    xgb_prob_train = xgb_model.predict_proba(X_train)[:, 1]

def evaluate(name, y_true, y_pred, y_prob=None):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    return [name, precision, recall, f1, fpr, roc]

rows = []
rows.append(evaluate("RandomForest", y_test, rf_pred_test, rf_prob_test))
rows.append(evaluate("LogisticRegression", y_test, lr_pred_test, lr_prob_test))
rows.append(evaluate("SVM", y_test, svm_pred_test, svm_prob_test))
if HAS_XGB:
    rows.append(evaluate("XGBoost", y_test, xgb_pred_test, xgb_prob_test))

results = pd.DataFrame(rows, columns=["Model", "Precision", "Recall", "F1", "FPR", "ROC_AUC"])
results.to_csv("results/model_results.csv", index=False)

joblib.dump(rf, "models/random_forest.joblib")
joblib.dump(lr, "models/logreg.joblib")
joblib.dump(svm, "models/svm.joblib")
if HAS_XGB:
    joblib.dump(xgb_model, "models/xgboost.joblib")

pd.DataFrame({"rf_prob_train": rf_prob_train}).to_csv("results/rf_prob_train.csv", index=False)
pd.DataFrame({"rf_prob_test": rf_prob_test}).to_csv("results/rf_prob_test.csv", index=False)
pd.DataFrame({"lr_prob_train": lr_prob_train, "svm_prob_train": svm_prob_train}).to_csv("results/linear_oof_train.csv", index=False)
pd.DataFrame({"lr_prob_test": lr_prob_test, "svm_prob_test": svm_prob_test}).to_csv("results/linear_test.csv", index=False)
if HAS_XGB:
    pd.DataFrame({"xgb_prob_train": xgb_prob_train}).to_csv("results/xgb_prob_train.csv", index=False)
    pd.DataFrame({"xgb_prob_test": xgb_prob_test}).to_csv("results/xgb_prob_test.csv", index=False)

print(results)
