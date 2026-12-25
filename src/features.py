import numpy as np

ENGINEERED_COLS = ["Power [W]", "Temp difference [K]", "Strain [min*Nm]"]


def add_engineered_features(df):
    """Return a copy of df with three physics-based features added."""
    data = df.copy()
    # Mechanical power: torque x angular speed (rpm -> rad/s)
    data["Power [W]"] = data["Torque [Nm]"] * data["Rotational speed [rpm]"] * 2 * np.pi / 60
    # Small difference means heat is not leaving the machine (heat dissipation)
    data["Temp difference [K]"] = data["Process temperature [K]"] - data["Air temperature [K]"]
    # Old tool under high load (overstrain)
    data["Strain [min*Nm]"] = data["Tool wear [min]"] * data["Torque [Nm]"]
    return data


if __name__ == "__main__":
       from src.datasets import load_dataset

    X, _ = load_dataset("ai4i")
    X_new = add_engineered_features(X)

    print("Before :", X.shape)
    print("After  :", X_new.shape)
    print("\nNew columns:", ENGINEERED_COLS)
    print("\nFirst 3 rows (new columns only):")
    print(X_new[ENGINEERED_COLS].head(3).round(1))
