import json
import logging
from pathlib import Path

Path("models").mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(parents=True, exist_ok=True)
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report, confusion_matrix)
from src.config import FEATURES, TARGET, RANDOM_STATE, TEST_SIZE, MODEL_PATH, METADATA_PATH, REPORTS_DIR
from src.data import load_data
from src.preprocessing import build_preprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

def main() -> None:
    df = load_data()
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.20, random_state=RANDOM_STATE, stratify=y_trainval
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1", "recall": "recall"},
            n_jobs=-1, error_score="raise")
        rows.append({"model": name, **{f"cv_{k}": float(v.mean()) for k, v in scores.items() if k.startswith("test_")}})
        fitted[name] = pipe
        logger.info("%s CV average precision: %.4f", name, scores["test_pr_auc"].mean())

    comparison = pd.DataFrame(rows).sort_values("cv_test_pr_auc", ascending=False)
    REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name]
    best.fit(X_train, y_train)
    # Select the decision threshold on validation data. Keep the test set untouched.
    validation_probabilities = best.predict_proba(X_val)[:, 1]
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_val, validation_probabilities)
    valid = (precision[:-1] >= 0.25) & (recall[:-1] > 0)
    if valid.any():
        idx = int((recall[:-1][valid]).argmax())
        threshold = float(thresholds[valid][idx])
    else:
        threshold = 0.5
    # Evaluate once on the held-out test set using the validation-selected threshold.
    test_probabilities = best.predict_proba(X_test)[:, 1]
    predictions = (test_probabilities >= threshold).astype(int)
    metrics = {
        "selected_model": best_name,
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "pr_auc": float(average_precision_score(y_test, test_probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Refit the deployable artifact on train + validation after threshold selection.
    best.fit(X_trainval, y_trainval)
    joblib.dump({"pipeline": best, "threshold": threshold, "feature_columns": FEATURES}, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS_DIR / "classification_report.txt").write_text(
        classification_report(y_test, predictions, zero_division=0), encoding="utf-8"
    )
    pd.DataFrame([metrics]).to_csv(REPORTS_DIR / "test_metrics.csv", index=False)
    logger.info("Saved best model %s; test PR-AUC %.4f", best_name, metrics["pr_auc"])
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
