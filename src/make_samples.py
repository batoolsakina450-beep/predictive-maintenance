import pandas as pd

from src.config import RAW_DIR, REPORTS_DIR

SAMPLE_ROWS = 100
OUT_DIR = REPORTS_DIR / "data_samples"


def read_sample(path):
    """First rows of a CSV or Excel file (None for any other file type)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=SAMPLE_ROWS)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=SAMPLE_ROWS)
    return None


def make_samples():
    """Save a small sample of every raw data file, because data/raw is not on GitHub."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(RAW_DIR.rglob("*")):
        df = read_sample(path)
        if df is None:
            continue
        out_name = f"{path.parent.name}__{path.stem}_sample.csv"
        df.to_csv(OUT_DIR / out_name, index=False)
        print(path.name, "->", out_name, df.shape)


if __name__ == "__main__":
    make_samples()
