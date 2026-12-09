import pandas as pd

IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\index.csv"

df = pd.read_csv(IFCT_PATH)

FOOD_CODE = "Food Code; code"
FOOD_NAME = "Food Name; name"

ingredients = [
    "tomato",
    "onion",
    "potato",
    "cauliflower"
]

for item in ingredients:

    print("\n" + "=" * 70)
    print("SEARCH:", item.upper())
    print("=" * 70)

    matches = df[
        df[FOOD_NAME]
        .astype(str)
        .str.lower()
        .str.contains(item, regex=False, na=False)
    ]

    for _, row in matches.iterrows():
        print(row[FOOD_CODE], "->", row[FOOD_NAME])