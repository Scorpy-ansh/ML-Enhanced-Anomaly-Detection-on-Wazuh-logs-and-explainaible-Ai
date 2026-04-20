import os
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, precision_recall_curve, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

os.makedirs("results", exist_ok=True)

X_train_df = pd.read_csv("data/X_train.csv")
X_test_df = pd.read_csv("data/X_test.csv")
y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

label_cols = {"failed_logins","network_connections","file_changes","unique_src_ips", "ti_hits"}
exclude = [c for c in label_cols if c in X_train_df.columns]
if exclude:
    print(f"Audit: Dropping potential leakage features used in labeling: {exclude}")
    X_train_df = X_train_df.drop(columns=exclude)
    X_test_df = X_test_df.drop(columns=exclude)

feature_names = list(X_train_df.columns)
X_train = X_train_df.values
X_test = X_test_df.values

def metric_row(name, y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    # Handle cases with no negatives or no positives
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    prauc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    return [name, precision, recall, f1, fpr, roc, prauc, thr, tp, fp, tn, fn]

leakage_report = []
leakage_report.append("--- DATA LEAKAGE AUDIT REPORT ---")
leakage_report.append(f"Dropped features used in ground-truth labeling: {', '.join(exclude)}")

corrs = []
for i, col in enumerate(feature_names):
    if len(np.unique(y_train)) > 1:
        c = np.corrcoef(X_train[:, i], y_train)[0,1]
        if np.isfinite(c):
            corrs.append((col, abs(c)))

high_corr = [c for c in corrs if c[1] >= 0.90] # Lowered threshold to 0.90 for stricter audit
if high_corr:
    leakage_report.append("Highly correlated features with label (>=0.90 abs corr): " + ", ".join([f"{k}:{v:.3f}" for k,v in high_corr]))
else:
    leakage_report.append("No features found with >0.90 correlation to labels. (Good)")

with open("results/leakage_audit.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(leakage_report))
print("Leakage audit report saved to results/leakage_audit.txt")

def tune_threshold(y_true, y_prob, min_recall=0.5, prefer_precision=True):
    p, r, t = precision_recall_curve(y_true, y_prob)
    best_thr, best_prec, best_rec, best_f1 = 0.5, 0.0, 0.0, 0.0
    for prec, rec, thr in zip(p[:-1], r[:-1], t):
        if rec >= min_recall:
            f1 = 2*prec*rec/(prec+rec+1e-12)
            if prefer_precision:
                if prec > best_prec or (abs(prec-best_prec) < 1e-6 and f1 > best_f1):
                    best_prec, best_rec, best_f1, best_thr = prec, rec, f1, thr
            else:
                if f1 > best_f1:
                    best_prec, best_rec, best_f1, best_thr = prec, rec, f1, thr
    if best_thr == 0.5:
        pr_auc = average_precision_score(y_true, y_prob)
        idx = np.argmax(2*p[:-1]*r[:-1]/(p[:-1]+r[:-1]+1e-12))
        best_thr = t[idx]
    return float(best_thr)

def fit_models(X, y):
    models = {}
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42
    )
    rf.fit(X, y)
    models["RandomForest"] = rf

    lr = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1, solver="lbfgs")
    lr.fit(X, y)
    models["LogisticRegression"] = lr

    svm = SVC(kernel="rbf", probability=False, class_weight="balanced", C=1.0, gamma="scale", random_state=42)
    svm.fit(X, y)
    models["SVM"] = svm

    if HAS_XGB:
        pos = y.sum()
        neg = len(y) - pos
        scale_pos = (neg / max(1, pos)) if pos > 0 else 1.0
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.08,
            max_depth=5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
            tree_method="hist"
        )
        xgb_model.fit(X, y)
        models["XGBoost"] = xgb_model
    return models

def predict_proba_any(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:,1]
    if hasattr(model, "decision_function"):
        z = model.decision_function(X)
        z = (z - z.min()) / (z.max() - z.min() + 1e-12)
        return z
    return model.predict(X).astype(float)

cv = TimeSeriesSplit(n_splits=5)
cv_rows = []
for fold, (tr, va) in enumerate(cv.split(X_train)):
    Xt, Xv = X_train[tr], X_train[va]
    yt, yv = y_train[tr], y_train[va]
    models = fit_models(Xt, yt)
    for name, mdl in models.items():
        prob = predict_proba_any(mdl, Xv)
        thr = tune_threshold(yv, prob, min_recall=0.5, prefer_precision=True)
        r = metric_row(f"{name}_cv{fold+1}", yv, prob, thr)
        cv_rows.append(r)

cv_cols = ["Model","Precision","Recall","F1","FPR","ROC_AUC","PR_AUC","Threshold","TP","FP","TN","FN"]
cv_df = pd.DataFrame(cv_rows, columns=cv_cols)
cv_df.to_csv("results/cv_results_timeseries.csv", index=False)

models = fit_models(X_train, y_train)
test_rows = []

X_test_perturbed = X_test.copy()
rng = np.random.default_rng(42)
noise = rng.normal(0, 0.05, size=X_test_perturbed.shape)
X_test_perturbed = X_test_perturbed + noise

for name, mdl in models.items():
    prob_test = predict_proba_any(mdl, X_test)
    thr = tune_threshold(y_train, predict_proba_any(mdl, X_train), min_recall=0.5, prefer_precision=True)
    test_rows.append(metric_row(name, y_test, prob_test, thr))

for name, mdl in models.items():
    prob_test = predict_proba_any(mdl, X_test_perturbed)
    thr = tune_threshold(y_train, predict_proba_any(mdl, X_train), min_recall=0.5, prefer_precision=True)
    test_rows.append(metric_row(name+"+noise", y_test, prob_test, thr))

test_df = pd.DataFrame(test_rows, columns=cv_cols)
test_df.to_csv("results/robust_eval_results.csv", index=False)

imp_rows = []
if "RandomForest" in models:
    rf = models["RandomForest"]
    if hasattr(rf, "feature_importances_"):
        imp = rf.feature_importances_
        idx = np.argsort(-imp)[:20]
        for i in idx:
            imp_rows.append(["RandomForest", feature_names[i], float(imp[i])])

if HAS_XGB and "XGBoost" in models:
    model = models["XGBoost"]
    try:
        imp_map = model.get_booster().get_score(importance_type="gain")
        for k,v in imp_map.items():
            try:
                idx = int(k.replace("f",""))
                name = feature_names[idx] if idx < len(feature_names) else k
            except Exception:
                name = k
            imp_rows.append(["XGBoost", name, float(v)])
    except Exception:
        pass

imp_df = pd.DataFrame(imp_rows, columns=["Model","Feature","Importance"])
imp_df.to_csv("results/feature_importance.csv", index=False)

before = []
if os.path.exists("results/model_results.csv"):
    df = pd.read_csv("results/model_results.csv")
    for _, r in df.iterrows():
        before.append([r["Model"], np.nan, r["Precision"], r["Recall"], r["F1"], r["FPR"], r.get("ROC_AUC", np.nan)])
before_df = pd.DataFrame(before, columns=["Model","Accuracy","Precision","Recall","F1","FPR","ROC_AUC"])
after_df = test_df[["Model","Precision","Recall","F1","FPR","ROC_AUC"]].copy()
after_df.insert(1, "Accuracy", np.nan)
cmp = pd.concat([before_df.assign(Phase="Before"), after_df.assign(Phase="After")], ignore_index=True)
cmp.to_csv("results/improvement_comparison.csv", index=False)

print("Leakage audit written to results/leakage_audit.txt")
print("CV results: results/cv_results_timeseries.csv")
print("Test results: results/robust_eval_results.csv")
print("Feature importances: results/feature_importance.csv")
print("Comparison: results/improvement_comparison.csv")
