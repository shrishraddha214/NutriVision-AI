import pandas as pd

# ============================================================
# NutriVision AI - IFCT 2017 Dataset Inspection
# ============================================================

IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\index.csv"

print("=" * 70)
print("NutriVision AI - IFCT 2017 Dataset Inspection")
print("=" * 70)

# Load dataset
df = pd.read_csv(IFCT_PATH)

print("\nDataset loaded successfully.")

# ------------------------------------------------------------
# Basic information
# ------------------------------------------------------------

print("\nRows:", len(df))
print("Columns:", len(df.columns))

# ------------------------------------------------------------
# Column names
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("COLUMN NAMES")
print("=" * 70)

for i, column in enumerate(df.columns, start=1):
    print(f"{i:02d}. {column}")

# ------------------------------------------------------------
# First 5 rows
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FIRST 5 ROWS")
print("=" * 70)

print(df.head().to_string())

# ------------------------------------------------------------
# Food name column candidates
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("POSSIBLE FOOD-NAME COLUMNS")
print("=" * 70)

for column in df.columns:

    column_lower = column.lower()

    if (
        "food" in column_lower
        or "name" in column_lower
        or "local" in column_lower
    ):
        print(column)

print("\n" + "=" * 70)
print("Inspection completed.")
print("=" * 70)