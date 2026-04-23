#!/usr/bin/env python3
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


def main() -> None:
    data_path = Path("creditcard.csv")
    if not data_path.exists():
        raise FileNotFoundError("creditcard.csv not found in current directory.")

    t0 = time.perf_counter()
    df = pd.read_csv(data_path)
    load_data_seconds = time.perf_counter() - t0

    if "Class" not in df.columns:
        raise ValueError("Dataset must contain 'Class' column as target.")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    t1 = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    training_seconds = time.perf_counter() - t1

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc_roc = roc_auc_score(y_test, y_proba)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)

    one_row = X_test.iloc[[0]]
    t2 = time.perf_counter()
    _ = model.predict_proba(one_row)
    one_row_latency_ms = (time.perf_counter() - t2) * 1000.0

    batch = X_test.iloc[:1000] if len(X_test) >= 1000 else X_test
    t3 = time.perf_counter()
    _ = model.predict_proba(batch)
    batch_seconds = time.perf_counter() - t3
    throughput_rows_per_second = len(batch) / max(batch_seconds, 1e-9)

    result = {
        "instance_type": "t3.micro",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "load_data_seconds": load_data_seconds,
        "training_seconds": training_seconds,
        "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
        "auc_roc": auc_roc,
        "accuracy": accuracy,
        "f1_score": f1,
        "precision": precision,
        "recall": recall,
        "inference_latency_ms_1_row": one_row_latency_ms,
        "inference_throughput_rows_per_second_1000_rows": throughput_rows_per_second,
    }

    print(json.dumps(result, indent=2))
    with open("benchmark_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
