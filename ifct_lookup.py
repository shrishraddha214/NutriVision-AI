import pandas as pd

IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\index.csv"

df = pd.read_csv(IFCT_PATH)

FOOD_CODE = "Food Code; code"
FOOD_NAME = "Food Name; name"
FOOD_GROUP = "Food Group; grup"
ENERGY = "Energy; enerc"
FAT = "Total Fat; fatce"
CARBS = "Carbohydrate; choavldf"
PROTEIN = "Protein; protcnt"


def find_food(search_term):

    matches = df[
        df[FOOD_NAME]
        .astype(str)
        .str.lower()
        .str.contains(search_term.lower(), regex=False, na=False)
    ]

    if len(matches) == 0:
        print(f"\nNo match found for: {search_term}")
        return

    print(f"\nMatches for: {search_term}")
    print("-" * 100)

    for _, row in matches.iterrows():
        print(f"Food Code : {row[FOOD_CODE]}")
        print(f"Food Name : {row[FOOD_NAME]}")
        print(f"Food Group: {row[FOOD_GROUP]}")
        print(f"Energy    : {row[ENERGY]}")
        print(f"Protein   : {row[PROTEIN]}")
        print(f"Carbs     : {row[CARBS]}")
        print(f"Fat       : {row[FAT]}")
        print("-" * 100)


# Test ingredients
ingredients = [
    "potato",
    "cauliflower",
    "wheat flour",
    "rice flakes",
    "paneer",
    "spinach",
    "rajmah",
    "chicken",
    "ghee",
    "oil"
]

for ingredient in ingredients:
    find_food(ingredient)