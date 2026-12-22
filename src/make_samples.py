from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "reports" / "data_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for path in sorted(RAW_DIR.rglob("*")):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, nrows=100)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, nrows=100)
    else:
        continue
    out_name = f"{path.parent.name}__{path.stem}_sample.csv"
    df.to_csv(OUT_DIR / out_name, index=False)
    print(path.name, "->", out_name, df.shape)