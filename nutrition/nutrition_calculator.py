import pandas as pd

# ============================================================
# NutriVision AI - IFCT Nutrition Calculator
# ============================================================

IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\index.csv"

df = pd.read_csv(IFCT_PATH)

# IFCT column names
FOOD_CODE = "Food Code; code"
FOOD_NAME = "Food Name; name"
ENERGY = "Energy; enerc"
FAT = "Total Fat; fatce"
CARBS = "Carbohydrate; choavldf"
PROTEIN = "Protein; protcnt"


# ------------------------------------------------------------
# Find exact IFCT food
# ------------------------------------------------------------

def get_food(food_code):
    result = df[df[FOOD_CODE] == food_code]

    if result.empty:
        raise ValueError(f"IFCT food code not found: {food_code}")

    return result.iloc[0]


# ------------------------------------------------------------
# Calculate nutrition for an ingredient
# ------------------------------------------------------------

def calculate_ingredient(food_code, grams):

    food = get_food(food_code)

    factor = grams / 100

    protein = float(food[PROTEIN]) * factor
    carbs = float(food[CARBS]) * factor
    fat = float(food[FAT]) * factor

    # Calculate energy from macros
    calories = (protein * 4) + (carbs * 4) + (fat * 9)

    return {
        "food_code": food_code,
        "food_name": food[FOOD_NAME],
        "grams": grams,
        "calories": calories,
        "protein": protein,
        "carbs": carbs,
        "fat": fat
    }


# ------------------------------------------------------------
# Pav Bhaji - prototype recipe
# ------------------------------------------------------------

# ------------------------------------------------------------
# Pav Bhaji - prototype recipe
# ------------------------------------------------------------

pav_bhaji_recipe = [
    {"code": "F006", "grams": 100},   # Potato, brown skin, big
    {"code": "D036", "grams": 50},    # Cauliflower
    {"code": "D075", "grams": 50},    # Tomato, ripe, hybrid
    {"code": "G017", "grams": 30},    # Onion, big
    {"code": "T012", "grams": 10},    # Sunflower oil
]

# ------------------------------------------------------------
# Calculate complete recipe
# ------------------------------------------------------------

total = {
    "calories": 0,
    "protein": 0,
    "carbs": 0,
    "fat": 0
}

print("=" * 80)
print("NutriVision AI - Pav Bhaji Nutrition Calculation")
print("=" * 80)

for ingredient in pav_bhaji_recipe:

    result = calculate_ingredient(
        ingredient["code"],
        ingredient["grams"]
    )

    print("\nIngredient:", result["food_name"])
    print("Quantity:", result["grams"], "g")
    print("Calories:", round(result["calories"], 2))
    print("Protein:", round(result["protein"], 2), "g")
    print("Carbs:", round(result["carbs"], 2), "g")
    print("Fat:", round(result["fat"], 2), "g")

    total["calories"] += result["calories"]
    total["protein"] += result["protein"]
    total["carbs"] += result["carbs"]
    total["fat"] += result["fat"]


print("\n" + "=" * 80)
print("TOTAL RECIPE NUTRITION")
print("=" * 80)

print("Calories :", round(total["calories"], 2), "kcal")
print("Protein  :", round(total["protein"], 2), "g")
print("Carbs    :", round(total["carbs"], 2), "g")
print("Fat      :", round(total["fat"], 2), "g")

print("=" * 80)