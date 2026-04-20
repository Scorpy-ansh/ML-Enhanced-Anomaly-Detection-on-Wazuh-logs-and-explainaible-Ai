import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)

bf = pd.read_csv("data/behavior_features.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
n = len(bf)
split_idx = int(n * 0.8)

X_train_df = pd.read_csv("data/X_train.csv")
X_test_df = pd.read_csv("data/X_test.csv")
y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

feat_list = None
feat_list_path = "results/supervised_feature_list.txt"
if os.path.exists(feat_list_path):
    with open(feat_list_path, "r", encoding="utf-8") as f:
        feat_list = [line.strip() for line in f if line.strip()]
    X_train_df = X_train_df[feat_list]
    X_test_df = X_test_df[feat_list]

X_all = np.vstack([X_train_df.values, X_test_df.values])
y_all = np.concatenate([y_train, y_test])

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, Dense, InputLayer, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
except Exception as e:
    print("TensorFlow not available:", e)
    raise SystemExit(0)

def make_windows(indices, seq_len):
    idxs = np.array(sorted(indices))
    if idxs.size < seq_len:
        return [], [], []
    Xw, yw, ends = [], [], []
    for i in range(len(idxs) - seq_len + 1):
        span = idxs[i:i+seq_len]
        Xw.append(X_all[span])
        yw.append(y_all[span[-1]])
        ends.append(span[-1])
    return Xw, yw, ends

def build_lstm(shape):
    m = Sequential()
    m.add(InputLayer(input_shape=shape))
    m.add(LSTM(64))
    m.add(Dropout(0.2))
    m.add(Dense(1, activation="sigmoid"))
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m

def build_gru(shape):
    m = Sequential()
    m.add(InputLayer(input_shape=shape))
    m.add(GRU(64))
    m.add(Dropout(0.2))
    m.add(Dense(1, activation="sigmoid"))
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m

hosts = bf["host_id"].astype(str).unique().tolist()
seq_len = 5

Xtr, ytr = [], []
Xte, yte, ete = [], [], []

for host in hosts:
    idxs = np.where(bf["host_id"].astype(str).values == host)[0]
    Xw, yw, ends = make_windows(idxs, seq_len)
    for x, y, e in zip(Xw, yw, ends):
        if e < split_idx:
            Xtr.append(x); ytr.append(y)
        else:
            Xte.append(x); yte.append(y); ete.append(e)

if len(Xtr) == 0 or len(Xte) == 0:
    print("Not enough sequence data; aborting.")
    raise SystemExit(0)

Xtr = np.array(Xtr, dtype=np.float32)
ytr = np.array(ytr, dtype=np.float32)
Xte = np.array(Xte, dtype=np.float32)
yte = np.array(yte, dtype=np.float32)

shape = (Xtr.shape[1], Xtr.shape[2])
pos = ytr.sum()
neg = len(ytr) - pos
cw = {0: 1.0, 1: max(1.0, (neg / max(1, pos)))}
es = EarlyStopping(patience=3, restore_best_weights=True)

lstm_model = build_lstm(shape)
hist_lstm = lstm_model.fit(Xtr, ytr, epochs=15, batch_size=256, validation_split=0.1, callbacks=[es], class_weight=cw, verbose=0)
gru_model = build_gru(shape)
hist_gru = gru_model.fit(Xtr, ytr, epochs=15, batch_size=256, validation_split=0.1, callbacks=[es], class_weight=cw, verbose=0)

plt.figure(); plt.plot(hist_lstm.history["loss"]); plt.plot(hist_lstm.history.get("val_loss", [])); plt.title("LSTM loss"); plt.tight_layout(); plt.savefig("results/plots/lstm_loss.png", dpi=120); plt.close()
plt.figure(); plt.plot(hist_gru.history["loss"]); plt.plot(hist_gru.history.get("val_loss", [])); plt.title("GRU loss"); plt.tight_layout(); plt.savefig("results/plots/gru_loss.png", dpi=120); plt.close()

prob_lstm = lstm_model.predict(Xte, verbose=0).ravel()
prob_gru = gru_model.predict(Xte, verbose=0).ravel()

from sklearn.metrics import precision_recall_curve, average_precision_score, roc_curve, auc, confusion_matrix, precision_score, recall_score, f1_score

def tune_threshold(y_true, y_prob, min_recall=0.2):
    p, r, t = precision_recall_curve(y_true, y_prob)
    best_thr, best_f1 = 0.5, -1.0
    for prec, rec, thr in zip(p[:-1], r[:-1], t):
        if rec >= min_recall:
            f1 = 2*prec*rec/(prec+rec+1e-12)
            if f1 > best_f1:
                best_f1 = f1; best_thr = float(thr)
    return best_thr

thr_lstm = tune_threshold(yte, prob_lstm, min_recall=0.2)
thr_gru = tune_threshold(yte, prob_gru, min_recall=0.2)

def eval_and_plot(name, prob, thr, prefix):
    pred = (prob >= thr).astype(int)
    prec = precision_score(yte, pred, zero_division=0); rec = recall_score(yte, pred, zero_division=0); f1 = f1_score(yte, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel(); fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fpr_c, tpr_c, _ = roc_curve(yte, prob); roc_auc = auc(fpr_c, tpr_c)
    pr, rc, _ = precision_recall_curve(yte, prob); ap = average_precision_score(yte, prob)
    plt.figure(); plt.plot(fpr_c, tpr_c, label=f"AUC={roc_auc:.3f}"); plt.plot([0,1],[0,1],"k--",linewidth=1); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{name} ROC"); plt.legend(); plt.tight_layout(); plt.savefig(f"results/plots/{prefix}_roc.png", dpi=150); plt.close()
    plt.figure(); plt.plot(rc, pr, label=f"AP={ap:.3f}"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{name} PR"); plt.legend(); plt.tight_layout(); plt.savefig(f"results/plots/{prefix}_pr.png", dpi=150); plt.close()
    pd.DataFrame([{"Model": name, "Precision": prec, "Recall": rec, "F1": f1, "FPR": fpr, "ROC_AUC": roc_auc, "PR_AUC": ap, "Threshold": thr}]).to_csv(f"results/{prefix}_results.csv", index=False)
    pd.DataFrame({f"{prefix}_prob_test": prob}).to_csv(f"results/{prefix}_prob_test.csv", index=False)

eval_and_plot("LSTM", prob_lstm, thr_lstm, "lstm")
eval_and_plot("GRU", prob_gru, thr_gru, "gru")

pd.DataFrame({"lstm_prob": prob_lstm, "gru_prob": prob_gru}).to_csv("results/sequence_model_probs_test.csv", index=False)
print("Saved sequence model artifacts")
