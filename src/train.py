import sys

import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split

from src.config import (
    CV_FOLDS, RANDOM_STATE, TEST_SIZE, DATASETS, processed_dir, report_dir, model_file,
)
from src.datasets import load_dataset
from src.pipeline import (
    build_pipeline, get_baseline_models, get_tuning_model, get_scoring, get_main_metric,
)
from src.evaluation import evaluate, evaluate_multiclass, plot_confusion_matrix

pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", None)


def section(title):
    """Print a clear step title."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
def split_data(X, y):
    """80% train, 20% test, with the same class balance in both (stratified)."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def save_split(X_train, X_test, y_train, y_test, out_dir, target):
    """Save the train and test sets as CSV files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train = X_train.copy()
    train[target] = y_train
    test = X_test.copy()
    test[target] = y_test
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    print("Saved:", out_dir / "train.csv")
    print("Saved:", out_dir / "test.csv")

def compare_baselines(X, y, spec, cv):
    """Cross-validate the baseline models on the training data."""
    scoring = get_scoring(spec["task"])
    main = get_main_metric(spec["task"])
    rows = []
    for name, model in get_baseline_models().items():
        print("Training:", name)
        pipe = build_pipeline(model, spec["engineered_features"])
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        row = {"model": name}
        for metric in scoring:
            row[metric] = scores[f"test_{metric}"].mean()
        row[f"{main}_std"] = scores[f"test_{main}"].std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(main, ascending=False).round(3)


def tune(X, y, spec, cv):
    """Grid search over Random Forest settings."""
    pipe = build_pipeline(get_tuning_model(), spec["engineered_features"])
    search = GridSearchCV(
        pipe,
        param_grid=spec["param_grid"],
        scoring=get_scoring(spec["task"]),
        refit=get_main_metric(spec["task"]),
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X, y)
    return search


def test_model(search, X_test, y_test, spec):
    """Evaluate the tuned model once on the held-out test set."""
    model = search.best_estimator_
    if spec["task"] == "binary":
        metrics, y_pred = evaluate(model, X_test, y_test)
        labels = ("No failure", "Failure")
    else:
        metrics, y_pred = evaluate_multiclass(model, X_test, y_test)
        labels = None

    cv_row = search.cv_results_
    best = search.best_index_
    comparison = pd.DataFrame({
        "CV (train)": {m: cv_row[f"mean_test_{m}"][best] for m in metrics},
        "Test": metrics,
    }).round(3)
    comparison["difference"] = (comparison["Test"] - comparison["CV (train)"]).round(3)
    return comparison, y_pred, labels


def run(name):
    """Full pipeline for one dataset: load, split, compare, tune, test, save."""
    spec = DATASETS[name]
    out_dir = report_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    section(f"1. Load data: {spec['title']}")
    X, y = load_dataset(name)
    print("Shape :", X.shape)
    print(y.value_counts().to_string())

    section("2. Train/test split (80/20, stratified)")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("Train :", len(X_train), "| Test :", len(X_test))
    save_split(X_train, X_test, y_train, y_test, processed_dir(name), spec["target"])

    section("3. Baseline models (5-fold CV, train data only)")
    baselines = compare_baselines(X_train, y_train, spec, cv)
    print("\n" + baselines.to_string(index=False))
    baselines.to_csv(out_dir / "baseline_cv.csv", index=False)

    section("4. GridSearchCV (Random Forest)")
    search = tune(X_train, y_train, spec, cv)
    n_combos = len(search.cv_results_["params"])
    print(f"{n_combos} combinations x {CV_FOLDS} folds = {n_combos * CV_FOLDS} fits")
    print("Best parameters :", search.best_params_)
    print(f"Best CV {get_main_metric(spec['task'])}:", round(search.best_score_, 3))
    pd.DataFrame(search.cv_results_).to_csv(out_dir / "gridsearch_cv.csv", index=False)

    section("5. Final evaluation on the held-out test set")
    comparison, y_pred, labels = test_model(search, X_test, y_test, spec)
    print("CV vs Test:")
    print(comparison)
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(pd.crosstab(y_test, y_pred, rownames=["Actual"], colnames=["Predicted"]))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=labels, digits=3, zero_division=0))
    comparison.to_csv(out_dir / "test_results.csv")
    plot_confusion_matrix(y_test, y_pred, out_dir / "confusion_matrix.png",
                          display_labels=labels, title=f"{name}: confusion matrix (test set)")

    section("6. Save model")
    model_file(name).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, model_file(name))
    print("Saved model:", model_file(name))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in DATASETS:
        print("Usage: python -m src.train <dataset>")
        print("Available:", list(DATASETS))
        sys.exit(1)
    run(sys.argv[1])