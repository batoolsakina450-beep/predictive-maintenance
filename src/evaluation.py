import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(model, X, y):
    """Predictions and binary metrics (failure = positive class)."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_proba),
    }
    return metrics, y_pred


def evaluate_multiclass(model, X, y):
    """Predictions and macro-averaged metrics for a multiclass model."""
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
    }
    return metrics, y_pred


def plot_confusion_matrix(y, y_pred, path,
                          display_labels=("No failure", "Failure"),
                          title="Confusion matrix (test set)"):
    """Save a confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, y_pred,
        display_labels=list(display_labels) if display_labels else None,
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)

def plot_feature_importance(model, path, title, top_n=10):
    """Save a bar chart of the inputs the Random Forest used most."""

    names = model.named_steps["prep"].get_feature_names_out()
    values = model.named_steps["model"].feature_importances_

    importance = pd.Series(values, index=names).sort_values(
        ascending=False
    ).head(top_n)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(importance.index[::-1], importance.values[::-1])

    ax.set_xlabel("Importance")
    ax.set_title(title)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)
    return importance


if __name__ == "__main__":

    from src.config import DATASETS, report_dir
    from src.predict import load_model

    for name in DATASETS:
        path = report_dir(name) / "feature_importance.png"

        importance = plot_feature_importance(
            load_model(name),
            path,
            f"{name}: most important inputs"
        )

        print(importance.round(3).to_string(), "\n")                             
