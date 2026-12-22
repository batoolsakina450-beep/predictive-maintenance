from pathlib import Path

# ===================== Project paths =====================
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# ===================== Common settings ===================
RANDOM_STATE = 42  # same result on every run
TEST_SIZE = 0.2    # 20% of the data is kept for the final test
CV_FOLDS = 5       # folds for cross-validation

# ===================== Raw data files ====================
AI4I_RAW_FILE = RAW_DIR / "ai4i" / "ai4i2020.csv"
FOOD_RAW_FILE = RAW_DIR / "food_processing" / "Data_Sensor_Failure.xlsx"
SCANIA_DIR = RAW_DIR / "scania" / "data"
SCANIA_SAMPLE_FRACTION = 0.5  # 0.5 = half of the trucks, 1.0 = all trucks
# ===================== Dataset registry ==================
# Every model in the project has one entry here.
# "task" is "binary" (Yes/No) or "multiclass" (more than two answers).
DATASETS = {
    "ai4i": {
        "title": "General manufacturing (milling machine): failure Yes/No",
        "target": "Machine failure",
        "task": "binary",
        "engineered_features": False,
        "param_grid": {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3, 5],
            "model__class_weight": ["balanced", "balanced_subsample"],
        },
    },
    "ai4i_failure_type": {
        "title": "General manufacturing (milling machine): failure type",
        "target": "Failure type",
        "task": "multiclass",
        "engineered_features": True,
        "param_grid": {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__class_weight": ["balanced", "balanced_subsample"],
        },
    },
    "food": {
        "title": "Food processing (cooling tunnel): failure Yes/No",
        "target": "Failure Label",
        "task": "binary",
        "engineered_features": False,
        "param_grid": {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3, 5],
            "model__class_weight": ["balanced", "balanced_subsample"],
        },
    },
    "scania": {
        "title": "Automotive (Scania trucks): Component X repair Yes/No",
        "target": "in_study_repair",
        "task": "binary",
        "engineered_features": False,
        "param_grid": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3, 5],
            "model__class_weight": ["balanced", "balanced_subsample"],
        },
    },
}


def processed_dir(name):
    """Folder for the saved train/test split of one dataset."""
    return PROCESSED_DIR / name


def report_dir(name):
    """Folder for results and figures of one dataset."""
    return REPORTS_DIR / name


def model_file(name):
    """Saved pipeline of one dataset."""
    return MODELS_DIR / f"{name}.pkl"