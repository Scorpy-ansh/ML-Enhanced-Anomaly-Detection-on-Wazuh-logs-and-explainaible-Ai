import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

os.makedirs("results", exist_ok=True)

X_train = pd.read_csv("data/X_train.csv").values
X_test = pd.read_csv("data/X_test.csv").values

iso = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42
)
iso.fit(X_train)

train_scores = iso.decision_function(X_train)
test_scores = iso.decision_function(X_test)

thr = np.percentile(train_scores, 2)
train_pred = (train_scores < thr).astype(int)
test_pred = (test_scores < thr).astype(int)

pd.DataFrame({"iso_score": train_scores, "iso_anomaly": train_pred}).to_csv("results/isolation_forest_train.csv", index=False)
pd.DataFrame({"iso_score": test_scores, "iso_anomaly": test_pred}).to_csv("results/isolation_forest_test.csv", index=False)

print("Isolation Forest saved train/test scores and labels")
