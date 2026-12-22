from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.features import add_engineered_features


# ===================== Preprocessing =====================
def build_preprocessor():
    """Impute + scale numeric columns, impute + one-hot encode text columns.
    Columns are found automatically by their data type."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])


# ===================== Full pipeline =====================
def build_pipeline(model, engineered_features=False):
    """[optional feature engineering] -> preprocessing -> model."""
    steps = []
    if engineered_features:
        steps.append(("features", FunctionTransformer(add_engineered_features)))
    steps.append(("prep", build_preprocessor()))
    steps.append(("model", model))
    return Pipeline(steps)


# ===================== Models =====================
def get_baseline_models():
    """Models compared with cross-validation before tuning."""
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }


def get_tuning_model():
    """Model used inside GridSearchCV."""
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)


# ===================== Scoring =====================
def get_scoring(task):
    """Metrics for cross-validation, depending on the task."""
    if task == "binary":
        return {
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": "recall",
            "f1": make_scorer(f1_score, zero_division=0),
            "roc_auc": "roc_auc",
        }
    return {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": "recall_macro",
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }


def get_main_metric(task):
    """Metric used to choose the best model."""
    return "f1" if task == "binary" else "f1_macro"


if __name__ == "__main__":
    from src.config import DATASETS
    from src.datasets import load_dataset

    for name, spec in DATASETS.items():
        X, y = load_dataset(name)
        pipe = build_pipeline(DummyClassifier(), spec["engineered_features"])
        X_t = pipe[:-1].fit_transform(X)  # every step except the model

        print("=" * 60)
        print(name)
        print("=" * 60)
        print("Pipeline steps :", list(pipe.named_steps))
        print("Shape          :", X.shape, "->", X_t.shape)
        print("Columns after preprocessing:")
        for col in pipe.named_steps["prep"].get_feature_names_out():
            print("   ", col)
        print("Main metric    :", get_main_metric(spec["task"]), "\n")