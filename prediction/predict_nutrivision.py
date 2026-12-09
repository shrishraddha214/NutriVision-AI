import json
import os

import pandas as pd
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image


# ============================================================
# FILE PATHS
# ============================================================
# MODEL_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\model\best_model.pth"
MODEL_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\nutrivision_model_v2\best_model.pth"
# CLASS_MAPPING_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\model\class_mapping.json"
CLASS_MAPPING_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\nutrivision_model_v2\class_mapping.json"
IFCT_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\data\index.csv"
RECIPE_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\data\recipe_database.json"


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")


# ============================================================
# LOAD CLASS MAPPING
# ============================================================

print("Loading class mapping...")

with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

# Your class_mapping.json format is:
# {
#     "aloo gobi": 0,
#     "aloo paratha": 1,
#     ...
# }

class_names = {
    int(index): food
    for food, index in class_mapping.items()
}

print(f"Classes loaded: {len(class_names)}")


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading EfficientNet-B0 model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model = models.efficientnet_b0(weights=None)

num_classes = len(class_names)

model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    num_classes
)


# ------------------------------------------------------------
# Handle checkpoint format
# ------------------------------------------------------------

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)


model.to(device)
model.eval()

print("Model loaded successfully.")


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD IFCT 2017 DATABASE
# ============================================================

print("Loading IFCT 2017 database...")

df = pd.read_csv(IFCT_PATH)

CODE_COL = "Food Code; code"
NAME_COL = "Food Name; name"
PROTEIN_COL = "Protein; protcnt"
CARBS_COL = "Carbohydrate; choavldf"
FAT_COL = "Total Fat; fatce"

print(f"IFCT rows loaded: {len(df)}")


# ============================================================
# LOAD RECIPE DATABASE
# ============================================================

print("Loading recipe database...")

with open(RECIPE_PATH, "r", encoding="utf-8") as file:
    recipes = json.load(file)

print(f"Recipes loaded: {len(recipes)}")


# ============================================================
# GET FOOD FROM IFCT
# ============================================================

def get_food(code):

    result = df[
        df[CODE_COL].astype(str).str.strip()
        == str(code).strip()
    ]

    if result.empty:
        return None

    return result.iloc[0]


# ============================================================
# CALCULATE RECIPE NUTRITION
# ============================================================

def calculate_recipe(food_name):

    # Check whether predicted food exists
    if food_name not in recipes:
        return None

    recipe = recipes[food_name]

    # Only recipes marked as prototype are currently usable
    if recipe.get("status") != "prototype":
        return None

    total = {
        "grams": 0.0,
        "calories": 0.0,
        "protein": 0.0,
        "carbs": 0.0,
        "fat": 0.0
    }

    for ingredient in recipe.get("ingredients", []):

        code = ingredient["code"]
        grams = float(ingredient["grams"])

        food = get_food(code)

        if food is None:

            print(
                f"\nWARNING: IFCT code {code} "
                f"was not found."
            )

            continue

        # ----------------------------------------------------
        # Nutrients per 100 g -> nutrients for actual grams
        # ----------------------------------------------------

        protein = (
            float(food[PROTEIN_COL])
            * grams
            / 100
        )

        carbs = (
            float(food[CARBS_COL])
            * grams
            / 100
        )

        fat = (
            float(food[FAT_COL])
            * grams
            / 100
        )

        # ----------------------------------------------------
        # Calculate calories from macros
        # ----------------------------------------------------

        calories = (
            (4 * protein)
            + (4 * carbs)
            + (9 * fat)
        )

        total["grams"] += grams
        total["calories"] += calories
        total["protein"] += protein
        total["carbs"] += carbs
        total["fat"] += fat

    return total


# ============================================================
# SCALE NUTRITION TO PORTION
# ============================================================

def scale_nutrition(total, serving_grams):

    if total["grams"] <= 0:
        return None

    factor = serving_grams / total["grams"]

    return {
        "calories": total["calories"] * factor,
        "protein": total["protein"] * factor,
        "carbs": total["carbs"] * factor,
        "fat": total["fat"] * factor
    }


# ============================================================
# PREDICT FOOD FROM IMAGE
# ============================================================

def predict_food(image_path):

    # --------------------------------------------------------
    # Check image path
    # --------------------------------------------------------

    if not os.path.exists(image_path):

        print("\nERROR: Image not found.")
        print("Check the image path and try again.")

        return


    # --------------------------------------------------------
    # Open image
    # --------------------------------------------------------

    try:

        image = Image.open(image_path).convert("RGB")

    except Exception as error:

        print("\nERROR: Could not open image.")
        print(error)

        return


    # --------------------------------------------------------
    # Preprocess image
    # --------------------------------------------------------

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)


    # --------------------------------------------------------
    # Model prediction
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]


    # --------------------------------------------------------
    # Top 5 predictions
    # --------------------------------------------------------

    top_count = min(5, len(class_names))

    top_probs, top_indices = torch.topk(
        probabilities,
        top_count
    )


    # ========================================================
    # DISPLAY FOOD PREDICTION
    # ========================================================

    print("\n")
    print("=" * 70)
    print("NUTRIVISION AI - FOOD RECOGNITION")
    print("=" * 70)

    print("\nTop Predictions:")

    for probability, index in zip(
        top_probs,
        top_indices
    ):

        food_name = class_names[int(index)]

        confidence = (
            probability.item()
            * 100
        )

        print(
            f"{food_name:<25} "
            f"{confidence:>7.2f}%"
        )


    # --------------------------------------------------------
    # Best prediction
    # --------------------------------------------------------

    predicted_index = int(
        top_indices[0]
    )

    predicted_food = class_names[
        predicted_index
    ]

    confidence = (
        top_probs[0].item()
        * 100
    )


    print("\n" + "-" * 70)

    print(
        f"Detected Food : "
        f"{predicted_food}"
    )

    print(
        f"Confidence    : "
        f"{confidence:.2f}%"
    )

    print("-" * 70)


    # ========================================================
    # NUTRITION LOOKUP
    # ========================================================

    total = calculate_recipe(
        predicted_food
    )


    # --------------------------------------------------------
    # Recipe not available
    # --------------------------------------------------------

    if total is None:

        print(
            "\nNutrition recipe is not "
            "available for this food yet."
        )

        print(
            "Food recognition is working, "
            "but its recipe composition "
            "has not been added yet."
        )

        return


    # --------------------------------------------------------
    # Recipe available
    # --------------------------------------------------------

    print(
        "\nNutrition recipe found."
    )

    print(
        f"Standard recipe weight: "
        f"{total['grams']:.0f} g"
    )


    # ========================================================
    # ASK PORTION SIZE
    # ========================================================

    while True:

        try:

            serving_grams = float(
                input(
                    "\nEnter portion size in grams "
                    "(example: 150): "
                )
            )

            if serving_grams <= 0:

                print(
                    "Please enter a value "
                    "greater than 0."
                )

                continue

            break

        except ValueError:

            print(
                "Please enter a valid number."
            )


    # ========================================================
    # SCALE NUTRITION
    # ========================================================

    result = scale_nutrition(
        total,
        serving_grams
    )


    if result is None:

        print(
            "\nERROR: Could not calculate "
            "portion nutrition."
        )

        return


    # ========================================================
    # FINAL NUTRITION RESULT
    # ========================================================

    print("\n")
    print("=" * 70)
    print("NUTRIVISION AI - NUTRITION RESULT")
    print("=" * 70)

    print(
        f"Food        : "
        f"{predicted_food}"
    )

    print(
        f"Confidence  : "
        f"{confidence:.2f}%"
    )

    print(
        f"Portion     : "
        f"{serving_grams:.0f} g"
    )

    print("-" * 70)

    print(
        f"Calories    : "
        f"{result['calories']:.2f} kcal"
    )

    print(
        f"Protein     : "
        f"{result['protein']:.2f} g"
    )

    print(
        f"Carbs       : "
        f"{result['carbs']:.2f} g"
    )

    print(
        f"Fat         : "
        f"{result['fat']:.2f} g"
    )

    print("=" * 70)

    print(
        "\nNote: Nutrition is based on the "
        "current recipe composition and "
        "IFCT 2017 ingredient data."
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

print("\n")
print("=" * 70)
print("NutriVision AI")
print("Indian Food Recognition + Nutrition Analysis")
print("=" * 70)

print(
    "\nEnter the FULL PATH of a food image."
)

image_path = input(
    "\nImage path: "
).strip().strip('"')


predict_food(image_path)