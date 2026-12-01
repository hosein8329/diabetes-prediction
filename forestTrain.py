from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold, train_test_split, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


start_time = time.time()

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes.csv"
MODEL_PATH = BASE_DIR / "diabetes_model.joblib"

TARGET_RECALL = 0.90
N_SPLITS = 5
RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Outcome"]).copy()
y = df["Outcome"]

missing_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in missing_columns:
    if column in X.columns:
        X[column] = X[column].replace(0, np.nan)

param_grid = {
    "max_depth": [4, 6, None],
    "min_samples_leaf": [2, 5],
    "max_features": ["sqrt", 0.5]
}


def build_model(params, n_estimators):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=params["max_depth"],
            min_samples_split=4,
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )


def find_threshold(y_true, probabilities, target_recall):
    best = {"threshold": 0.0, "precision": -1.0, "recall": 0.0, "f1": 0.0}

    for threshold in np.linspace(0.0, 1.0, 501):
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(y_true, predictions, zero_division=0)
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)

        if recall >= target_recall:
            if (
                precision > best["precision"] or
                (precision == best["precision"] and f1 > best["f1"])
            ):
                best = {
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1
                }

    return best


def run_cv(params, n_estimators):
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    oof_probabilities = np.zeros(len(X))
    fold_thresholds = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_fold_train = X.iloc[train_idx]
        y_fold_train = y.iloc[train_idx]
        X_fold_test = X.iloc[test_idx]

        X_inner_train, X_val, y_inner_train, y_val = train_test_split(
            X_fold_train,
            y_fold_train,
            test_size=0.25,
            random_state=RANDOM_STATE + fold,
            stratify=y_fold_train
        )

        threshold_model = build_model(params, n_estimators)
        threshold_model.fit(X_inner_train, y_inner_train)
        val_probabilities = threshold_model.predict_proba(X_val)[:, 1]

        fold_thresholds.append(
            find_threshold(y_val, val_probabilities, TARGET_RECALL)["threshold"]
        )

        fold_model = build_model(params, n_estimators)
        fold_model.fit(X_fold_train, y_fold_train)
        oof_probabilities[test_idx] = fold_model.predict_proba(X_fold_test)[:, 1]

    final_threshold = float(np.median(fold_thresholds))
    oof_predictions = (oof_probabilities >= final_threshold).astype(int)

    return {
        "params": params,
        "threshold": final_threshold,
        "probabilities": oof_probabilities,
        "predictions": oof_predictions,
        "precision": precision_score(y, oof_predictions, zero_division=0),
        "recall": recall_score(y, oof_predictions, zero_division=0),
        "f1": f1_score(y, oof_predictions, zero_division=0),
        "auc": roc_auc_score(y, oof_probabilities),
        "ap": average_precision_score(y, oof_probabilities)
    }


results = []
grid = list(ParameterGrid(param_grid))

for i, params in enumerate(grid, start=1):
    result = run_cv(params, 300)
    results.append(result)

    print(
        f"[{i}/{len(grid)}] {params} | "
        f"Precision: {result['precision']:.4f} | "
        f"Recall: {result['recall']:.4f} | "
        f"F1: {result['f1']:.4f} | "
        f"AUC: {result['auc']:.4f} | "
        f"AP: {result['ap']:.4f} | "
        f"Threshold: {result['threshold']:.3f}"
    )

best_search = max(
    results,
    key=lambda r: (r["precision"], r["ap"], r["recall"], r["f1"])
)

best_params = best_search["params"]

print("\n========== BEST PARAMETERS ==========")
print(best_params)

best_result = run_cv(best_params, 600)
final_threshold = best_result["threshold"]
oof_probabilities = best_result["probabilities"]
oof_predictions = best_result["predictions"]

print("\n========== CROSS VALIDATION RESULTS ==========")
print("Accuracy:", round(accuracy_score(y, oof_predictions), 4))
print("Precision:", round(precision_score(y, oof_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y, oof_predictions, zero_division=0), 4))
print("F1 Score:", round(f1_score(y, oof_predictions, zero_division=0), 4))
print("ROC AUC:", round(roc_auc_score(y, oof_probabilities), 4))
print("Average Precision:", round(average_precision_score(y, oof_probabilities), 4))

print("\nClassification Report")
print(classification_report(y, oof_predictions, zero_division=0))

cm = confusion_matrix(y, oof_predictions)

print("\nConfusion Matrix")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix Details")
print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)
print("Missed Diabetes Patients (%):", round(fn / (fn + tp) * 100, 2))

print("\nFinal Threshold:", round(final_threshold, 3))

final_model = build_model(best_params, 600)
final_model.fit(X, y)
final_model.threshold_ = final_threshold

joblib.dump(final_model, MODEL_PATH)

print("\nModel Saved:", MODEL_PATH)
print("Total Execution Time:", round(time.time() - start_time, 2), "seconds")
