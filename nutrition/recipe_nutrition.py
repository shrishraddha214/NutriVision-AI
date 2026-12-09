import json
import pandas as pd

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

IFCT_FILE = "index.csv"
RECIPE_FILE = "recipe_database.json"


# --------------------------------------------------
# LOAD IFCT DATABASE
# --------------------------------------------------

df = pd.read_csv(IFCT_FILE)

CODE_COL = "Food Code; code"
NAME_COL = "Food Name; name"
PROTEIN_COL = "Protein; protcnt"
CARBS_COL = "Carbohydrate; choavldf"
FAT_COL = "Total Fat; fatce"


# --------------------------------------------------
# LOAD RECIPE DATABASE
# --------------------------------------------------

with open(RECIPE_FILE, "r", encoding="utf-8") as file:
    recipes = json.load(file)


# --------------------------------------------------
# GET IFCT FOOD
# --------------------------------------------------

def get_food(code):

    result = df[df[CODE_COL].astype(str).str.strip() == code]

    if result.empty:
        return None

    return result.iloc[0]


# --------------------------------------------------
# CALCULATE ONE INGREDIENT
# --------------------------------------------------

def calculate_ingredient(code, grams):

    food = get_food(code)

    if food is None:
        print(f"WARNING: IFCT code {code} not found")
        return None

    protein = float(food[PROTEIN_COL]) * grams / 100
    carbs = float(food[CARBS_COL]) * grams / 100
    fat = float(food[FAT_COL]) * grams / 100

    # Calculate calories from macronutrients
    calories = (
        4 * protein +
        4 * carbs +
        9 * fat
    )

    return {
        "name": food[NAME_COL],
        "grams": grams,
        "calories": calories,
        "protein": protein,
        "carbs": carbs,
        "fat": fat
    }


# --------------------------------------------------
# CALCULATE RECIPE
# --------------------------------------------------

def calculate_recipe(food_name):

    if food_name not in recipes:
        print(f"Food '{food_name}' not found.")
        return None

    recipe = recipes[food_name]

    if recipe["status"] != "prototype":
        print(f"\nRecipe status: {recipe['status']}")
        print("Nutrition composition is not available yet.")
        return None

    total = {
        "calories": 0,
        "protein": 0,
        "carbs": 0,
        "fat": 0,
        "grams": 0
    }

    print("\n" + "=" * 70)
    print(f"NutriVision Nutrition Analysis: {food_name.title()}")
    print("=" * 70)

    for ingredient in recipe["ingredients"]:

        result = calculate_ingredient(
            ingredient["code"],
            ingredient["grams"]
        )

        if result is None:
            continue

        print(f"\nIngredient : {result['name']}")
        print(f"Quantity   : {result['grams']} g")
        print(f"Calories   : {result['calories']:.2f} kcal")
        print(f"Protein    : {result['protein']:.2f} g")
        print(f"Carbs      : {result['carbs']:.2f} g")
        print(f"Fat        : {result['fat']:.2f} g")

        total["calories"] += result["calories"]
        total["protein"] += result["protein"]
        total["carbs"] += result["carbs"]
        total["fat"] += result["fat"]
        total["grams"] += result["grams"]

    print("\n" + "=" * 70)
    print("TOTAL RECIPE NUTRITION")
    print("=" * 70)

    print(f"Recipe Weight : {total['grams']} g")
    print(f"Calories      : {total['calories']:.2f} kcal")
    print(f"Protein       : {total['protein']:.2f} g")
    print(f"Carbs         : {total['carbs']:.2f} g")
    print(f"Fat           : {total['fat']:.2f} g")

    print("=" * 70)

    return total

# --------------------------------------------------
# SCALE NUTRITION TO SERVING SIZE
# --------------------------------------------------

def scale_nutrition(total, serving_grams):

    recipe_weight = total["grams"]

    if recipe_weight <= 0:
        return None

    factor = serving_grams / recipe_weight

    return {
        "grams": serving_grams,
        "calories": total["calories"] * factor,
        "protein": total["protein"] * factor,
        "carbs": total["carbs"] * factor,
        "fat": total["fat"] * factor
    }

# --------------------------------------------------
# TEST
# --------------------------------------------------

total = calculate_recipe("pav bhaji")

if total:

    serving = 150

    result = scale_nutrition(total, serving)

    print("\n" + "=" * 70)
    print(f"NUTRITION FOR {serving} g SERVING")
    print("=" * 70)

    print(f"Calories : {result['calories']:.2f} kcal")
    print(f"Protein  : {result['protein']:.2f} g")
    print(f"Carbs    : {result['carbs']:.2f} g")
    print(f"Fat      : {result['fat']:.2f} g")

    print("=" * 70)