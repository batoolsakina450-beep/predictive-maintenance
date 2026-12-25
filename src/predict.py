import joblib
import pandas as pd

from src.config import DATASETS, model_file , processed_dir

# (minimum probability, risk level, maintenance action)
RISK_LEVELS = [
    (0.50, "High", "Stop the machine and inspect it immediately. Alert the maintenance team."),
    (0.20, "Medium", "Check this machine at the next scheduled maintenance."),
    (0.00, "Low", "Continue normal operation."),
]


def load_model(name):
    """Load the saved pipeline of one dataset."""
    return joblib.load(model_file(name))


def input_columns(model):
    """Input column names the pipeline was trained on."""
    return list(model.feature_names_in_)


def to_frame(model, machine):
    """Turn one machine (a dict) into a one-row DataFrame in the right column order."""
    columns = input_columns(model)
    missing = [col for col in columns if col not in machine]
    if missing:
        raise ValueError(f"Missing input values: {missing}")
    return pd.DataFrame([machine], columns=columns)


def get_risk(probability):
    """Risk level and action for a failure probability (0 to 1)."""
    for min_prob, level, action in RISK_LEVELS:
        if probability >= min_prob:
            return level, action


def predict_binary(model, machine):
    """Failure Yes/No, probability, risk level and action."""
    X = to_frame(model, machine)
    probability = model.predict_proba(X)[0, 1]
    prediction = int(model.predict(X)[0])
    level, action = get_risk(probability)
    return {
        "failure": "Yes" if prediction == 1 else "No",
                "probability": round(float(probability) * 100, 1),
        "risk_level": level,
        "action": action,
    }


def predict_multiclass(model, machine):
    """Most likely class and the probability of every class (highest first)."""
    X = to_frame(model, machine)
    probabilities = model.predict_proba(X)[0]
    ranked = sorted(zip(model.classes_, probabilities), key=lambda pair: pair[1], reverse=True)
    return {
        "prediction": ranked[0][0],
        "probabilities": {cls: round(float(prob) * 100, 1) for cls, prob in ranked},
    }


def predict(name, model, machine):
    """Use the right prediction function for the dataset's task."""
    if DATASETS[name]["task"] == "binary":
        return predict_binary(model, machine)
    return predict_multiclass(model, machine)

def examples_from_test(name):
    """One healthy and one failed machine from the held-out test set."""
    target = DATASETS[name]["target"]
    test = pd.read_csv(processed_dir(name) / "test.csv")
    examples = {}
    for label, title in [(0, "Actual: No failure"), (1, "Actual: Failure")]:
        row = test[test[target] == label].iloc[0]
        examples[title] = row.drop(target).to_dict()
    return examples

if __name__ == "__main__":
    examples = {
        "Normal machine": {
            "Type": "M", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 50,
        },
        "Overload (low RPM, high torque, worn tool)": {
            "Type": "L", "Air temperature [K]": 302.5, "Process temperature [K]": 310.5,
            "Rotational speed [rpm]": 1300, "Torque [Nm]": 65.0, "Tool wear [min]": 210,
        },
        "Very high RPM, low torque": {
            "Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 2800, "Torque [Nm]": 5.0, "Tool wear [min]": 100,
        },
    }

    for name in ["ai4i", "ai4i_failure_type"]:
        model = load_model(name)
        print("=" * 60)
        print(name, "| inputs:", input_columns(model))
        print("=" * 60)
        for title, machine in examples.items():
            print(f"{title}: {predict(name, model, machine)}")
        print()
            
    # Food and SCANIA: rows from the test set, so the answer can be checked
    for name in ["food", "scania"]:
        model = load_model(name)
        print("=" * 60)
        print(name, "| number of inputs:", len(input_columns(model)))
        print("=" * 60)
        for title, machine in examples_from_test(name).items():
            print(f"{title}: {predict(name, model, machine)}")
        print()
