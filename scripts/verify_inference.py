"""Verify inference from the exported .joblib model, without the notebook.

Run from the project root:

    python scripts/verify_inference.py

Acceptance criteria (task Section 3):
- load works in a fresh process,
- one row returns a probability between 0 and 1,
- the value matches the notebook (validation metric reproduces threshold.json),
- a row with missing values (-1 / null) does not crash,
- exits with code 0.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

MODEL_PATH = Path("models/fraud_model.joblib")
THRESHOLD_PATH = Path("models/threshold.json")
DATA_PATH = Path("data/raw/Base.csv")

SEED = 42
FPR_LIMIT = 0.05
MONTHS = [0, 1, 2, 3]
TRAIN_MONTHS = [0, 1, 2]
VAL_MONTHS = [3]

DROP_COLS = ["label", "month"]


def tpr_at_fpr(y_true, y_score, fpr_limit=FPR_LIMIT):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    ok = fpr <= fpr_limit
    if not ok.any():
        return 0.0, float(fpr[0]), float(thresholds[0])
    ok_idx = np.where(ok)[0]
    idx = int(np.argmax(tpr[ok]))
    return float(tpr[ok_idx[idx]]), float(fpr[ok_idx[idx]]), float(thresholds[ok_idx[idx]])


def main():
    # 1. Load the model from disk (fresh process).
    model = joblib.load(MODEL_PATH)
    with open(THRESHOLD_PATH) as fh:
        saved = json.load(fh)
    threshold = float(saved["threshold"])
    print(f"Loaded model: {type(model).__name__}")
    print(f"Steps: {[name for name, _ in model.steps]}")
    print(f"Threshold: {threshold}")

    # Rebuild training/validation data the same way the notebook does.
    df = pd.read_csv(DATA_PATH)
    df = df[df["month"].isin(MONTHS)].copy()
    df = df.rename(columns={"fraud_bool": "label"})
    train_df = df[df["month"].isin(TRAIN_MONTHS)].copy()
    val_df = df[df["month"].isin(VAL_MONTHS)].copy()
    X_train = train_df.drop(columns=DROP_COLS)
    X_val = val_df.drop(columns=DROP_COLS)
    y_val = val_df["label"].astype(int).values
    feature_cols = X_train.columns.tolist()

    # Replace -1 with NaN in the columns that use it as missing (notebook did this).
    MISSING_NEG_COLS = [
        c for c in feature_cols if (X_train[c] == -1).any() or (X_val[c] == -1).any()
    ]
    X_train_proc = X_train.copy()
    X_val_proc = X_val.copy()
    for c in MISSING_NEG_COLS:
        X_train_proc[c] = X_train_proc[c].replace(-1, np.nan)
        X_val_proc[c] = X_val_proc[c].replace(-1, np.nan)

    # 2. One-row DataFrame with the exact training feature columns (not a NumPy array).
    row = X_val_proc.iloc[0:1].copy()
    row = row[feature_cols]
    score = float(model.predict_proba(row)[:, 1][0])
    is_fraud = bool(score >= threshold)
    print(f"\nCase A - validation row 0: fraud_score={score}, is_fraud={is_fraud}")
    assert 0.0 <= score <= 1.0, f"score out of range: {score}"

    # 3. Matches the notebook: the loaded pipeline must reproduce the validation
    #    TPR@FPR5 recorded in threshold.json (written by the notebook).
    loaded_score = model.predict_proba(X_val_proc[feature_cols])[:, 1]
    tpr, fpr, thr = tpr_at_fpr(y_val, loaded_score)
    saved_tpr = float(saved["validation_tpr_at_fpr5"])
    print(f"Case A - validation TPR@FPR5: loaded={tpr:.6f} notebook={saved_tpr:.6f}")
    assert abs(tpr - saved_tpr) <= 1e-6, f"TPR mismatch: {tpr} vs {saved_tpr}"
    assert abs(thr - threshold) <= 1e-6, f"threshold mismatch: {thr} vs {threshold}"
    print("Case A - MATCH (reproduces notebook result within 1e-6)")

    # 4. Case B - a row with missing values (-1 / null) must not crash.
    missing_row = X_val_proc.iloc[0:1].copy()
    for c in MISSING_NEG_COLS[:3]:
        missing_row[c] = np.nan
    missing_row = missing_row[feature_cols]
    missing_score = float(model.predict_proba(missing_row)[:, 1][0])
    print(f"\nCase B - row with missing values: fraud_score={missing_score} (no crash)")
    assert 0.0 <= missing_score <= 1.0

    # Also test -1 passed through (raw, before NaN replacement) does not crash.
    raw_missing = X_val.iloc[0:1].copy()
    for c in MISSING_NEG_COLS[:3]:
        raw_missing[c] = -1
    raw_missing = raw_missing[feature_cols]
    _ = float(model.predict_proba(raw_missing)[:, 1][0])
    print("Case B - row with -1 codes: no crash")

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
