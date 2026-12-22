import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AI4I_RAW_FILE, FOOD_RAW_FILE, SCANIA_DIR, SCANIA_SAMPLE_FRACTION,
    RANDOM_STATE, DATASETS, processed_dir,
)

# ===================== AI4I 2020 =====================
AI4I_INPUTS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
AI4I_FAILURE_TYPES = ["HDF", "OSF", "PWF", "TWF"]  # RNF is excluded (random)


def load_ai4i():
    """Inputs and Machine failure (0/1) for all 10,000 machines."""
    df = pd.read_csv(AI4I_RAW_FILE)
    X = df[AI4I_INPUTS]
    y = df[DATASETS["ai4i"]["target"]]
    return X, y


def load_ai4i_failure_type():
    """Inputs and failure type for machines with exactly one type (RNF excluded)."""
    df = pd.read_csv(AI4I_RAW_FILE)
    one_type = df[AI4I_FAILURE_TYPES + ["RNF"]].sum(axis=1) == 1
    not_rnf = df["RNF"] == 0
    df = df[one_type & not_rnf]

    X = df[AI4I_INPUTS]
    y = df[AI4I_FAILURE_TYPES].idxmax(axis=1).rename(DATASETS["ai4i_failure_type"]["target"])
    return X, y


# ===================== Food processing =====================
FOOD_SHEET = "Data_sensors"


def load_food():
    """Cooling tunnel sensors and failure label (simulated food plant data)."""
    df = pd.read_excel(FOOD_RAW_FILE, sheet_name=FOOD_SHEET)
    target = DATASETS["food"]["target"]
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


# ===================== SCANIA Component X =====================
SCANIA_CHUNK_SIZE = 200_000  # rows read from the big file at a time


def sample_vehicles(tte):
    """Stratified sample of trucks (not rows), so every truck keeps its full history."""
    if SCANIA_SAMPLE_FRACTION >= 1:
        return tte
    sample, _ = train_test_split(
        tte,
        train_size=SCANIA_SAMPLE_FRACTION,
        stratify=tte[DATASETS["scania"]["target"]],
        random_state=RANDOM_STATE,
    )
    return sample


def last_readouts(vehicle_ids):
    """Read the big readouts file in chunks and keep the last readout of each truck."""
    parts = []
    rows_read = 0
    for chunk in pd.read_csv(SCANIA_DIR / "train_operational_readouts.csv",
                             chunksize=SCANIA_CHUNK_SIZE):
        rows_read += len(chunk)
        chunk = chunk[chunk["vehicle_id"].isin(vehicle_ids)]
        parts.append(chunk.sort_values("time_step").groupby("vehicle_id").tail(1))
        print(f"  rows read: {rows_read:,}")
    readouts = pd.concat(parts)
    # A truck can be split across two chunks, so keep its overall last readout
    return readouts.sort_values("time_step").groupby("vehicle_id").tail(1)


def build_scania_table():
    """One row per truck: target + specifications + last readout."""
    target = DATASETS["scania"]["target"]
    tte = pd.read_csv(SCANIA_DIR / "train_tte.csv")
    specs = pd.read_csv(SCANIA_DIR / "train_specifications.csv")

    tte = sample_vehicles(tte)
    print(f"Trucks in sample: {len(tte):,}")
    readouts = last_readouts(set(tte["vehicle_id"]))

    table = tte[["vehicle_id", target]].merge(specs, on="vehicle_id")
    return table.merge(readouts, on="vehicle_id")


def load_scania():
    """Truck inputs and Component X repair (0/1). Built once, then read from a cache file."""
    cache = processed_dir("scania") / f"vehicles_{round(SCANIA_SAMPLE_FRACTION * 100)}pct.csv"
    if cache.exists():
        table = pd.read_csv(cache)
    else:
        print("Building SCANIA table (first time only, this can take a few minutes)...")
        table = build_scania_table()
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache, index=False)
        print("Saved cache:", cache)

    target = DATASETS["scania"]["target"]
    X = table.drop(columns=["vehicle_id", "time_step", target])
    y = table[target]
    return X, y


# ===================== Registry of loaders =====================
LOADERS = {
    "ai4i": load_ai4i,
    "ai4i_failure_type": load_ai4i_failure_type,
    "food": load_food,
    "scania": load_scania,
}


def load_dataset(name):
    """Load inputs (X) and target (y) of any dataset by its name."""
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(LOADERS)}")
    return LOADERS[name]()


if __name__ == "__main__":
    names = sys.argv[1:] or list(LOADERS)
    for name in names:
        X, y = load_dataset(name)
        print("=" * 60)
        print(f"{name}: {DATASETS[name]['title']}")
        print("=" * 60)
        print("X shape :", X.shape)
        if X.shape[1] <= 15:
            print("Inputs  :", list(X.columns))
        else:
            print("Inputs  :", list(X.columns[:12]), "...")
        print("Missing :", int(X.isnull().sum().sum()))
        print("Target  :", y.name)
        print(y.value_counts().to_string(), "\n")