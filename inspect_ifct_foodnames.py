import pandas as pd

IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\index.csv"

df = pd.read_csv(IFCT_PATH)

FOOD_NAME = "Food Name; name"

print("=" * 100)
print("IFCT 2017 - ALL FOOD NAMES")
print("=" * 100)

for i, name in enumerate(df[FOOD_NAME].dropna(), start=1):
    print(f"{i:3}. {name}")

print("\n")
print("=" * 100)
print("TOTAL FOOD RECORDS:", len(df))
print("=" * 100)