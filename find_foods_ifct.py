import pandas as pd

# ============================================================
# NutriVision AI - IFCT 2017 Food Matching
# ============================================================

IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\index.csv"

df = pd.read_csv(IFCT_PATH)

# Actual column names in this IFCT CSV
FOOD_CODE = "Food Code; code"
FOOD_NAME = "Food Name; name"
FOOD_GROUP = "Food Group; grup"
ENERGY = "Energy; enerc"
FAT = "Total Fat; fatce"
CARBS = "Carbohydrate; choavldf"
PROTEIN = "Protein; protcnt"

# ------------------------------------------------------------
# Foods currently supported by our trained model
# ------------------------------------------------------------

MODEL_FOODS = [
    "aloo gobi",
    "aloo paratha",
    "biryani",
    "chana masala",
    "chapati",
    "chicken wings",
    "dhokla",
    "idli",
    "jalebi",
    "masala dosa",
    "palak paneer",
    "paneer masala",
    "poha",
    "pav bhaji",
    "rajma chawal",
    "rasgulla",
    "samosa",
    "seekh kebab",
    "uttapam",
    "vada pav"
]

# ------------------------------------------------------------
# Normalize IFCT food names
# ------------------------------------------------------------

df["food_name_clean"] = (
    df[FOOD_NAME]
    .astype(str)
    .str.lower()
    .str.strip()
)

print("=" * 90)
print("NutriVision AI - IFCT 2017 Food Matching")
print("=" * 90)

found = 0
not_found = 0

# ------------------------------------------------------------
# Search each model food
# ------------------------------------------------------------

for food in MODEL_FOODS:

    print("\n" + "-" * 90)
    print(f"SEARCH: {food.upper()}")

    matches = df[
        df["food_name_clean"].str.contains(
            food,
            case=False,
            na=False,
            regex=False
        )
    ]

    if len(matches) == 0:

        print("❌ No direct match found")
        not_found += 1

    else:

        print(f"✅ {len(matches)} match(es) found")
        found += 1

        print(
            matches[
                [
                    FOOD_CODE,
                    FOOD_NAME,
                    FOOD_GROUP,
                    ENERGY,
                    PROTEIN,
                    CARBS,
                    FAT
                ]
            ].to_string(index=False)
        )

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("\n" + "=" * 90)
print("MATCHING SUMMARY")
print("=" * 90)

print(f"Model foods checked : {len(MODEL_FOODS)}")
print(f"Foods with matches  : {found}")
print(f"Foods without match : {not_found}")

print("\nMatching completed.")