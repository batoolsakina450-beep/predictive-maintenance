import sys

import pandas as pd

from src.config import RAW_DIR

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)

FULL_READ_LIMIT_MB = 50  # files smaller than this are fully loaded


def header(title):
    """Print a clear section title."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def list_files(folder):
    """Print every file in the folder with its size."""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    print(f"Folder      : {folder}")
    print(f"Files found : {len(files)}\n")
    for path in files:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {path.relative_to(folder)}  ->  {size_mb:.1f} MB")
    return files


def describe_columns(df):
    """Print column names (shortened if there are many)."""
    print("Columns :", df.shape[1])
    if df.shape[1] <= 30:
        print("Names   :", list(df.columns))
    else:
        print("First 15 names:", list(df.columns[:15]))
        print("Last 5 names  :", list(df.columns[-5:]))


def count_csv_rows(path):
    """Count data rows without loading the whole file into memory."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f) - 1


def preview_csv(path, n_rows=3):
    """Show size, columns and first rows of a CSV file."""
    header(path.name)
    df = pd.read_csv(path, nrows=n_rows)
    print("Rows    :", count_csv_rows(path))
    describe_columns(df)
    print("\nFirst rows:")
    print(df.head(n_rows))


def preview_excel(path, n_rows=3):
    """Show size, columns and first rows of every sheet in an Excel file."""
    size_mb = path.stat().st_size / (1024 * 1024)
    for sheet in pd.ExcelFile(path).sheet_names:
        header(f"{path.name}  |  sheet: {sheet}")
        if size_mb < FULL_READ_LIMIT_MB:
            df = pd.read_excel(path, sheet_name=sheet)
            print("Rows    :", len(df))
        else:
            df = pd.read_excel(path, sheet_name=sheet, nrows=n_rows)
            print("Rows    : (file too large to count quickly)")
        describe_columns(df)
        print("\nFirst rows:")
        print(df.head(n_rows))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.inspect_data <folder name inside data/raw>")
        sys.exit(1)

    folder = RAW_DIR / sys.argv[1]
    if not folder.exists():
        print("Folder not found:", folder)
        sys.exit(1)

    for path in list_files(folder):
        suffix = path.suffix.lower()
        if suffix == ".csv":
            preview_csv(path)
        elif suffix == ".xlsx":
            preview_excel(path)