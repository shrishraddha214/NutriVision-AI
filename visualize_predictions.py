import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\91895\Downloads\NutriVision_dataset"
MODEL_DIR = os.path.join(BASE_DIR, "nutrivision_model")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASS_MAPPING_PATH = os.path.join(MODEL_DIR, "class_mapping.json")

DATASET_PATH = os.path.join(BASE_DIR, "khana", "pav bhaji")

OUTPUT_PATH = os.path.join(BASE_DIR, "pav_bhaji_prediction_visualization.png")

NUM_IMAGES = 20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# HEADER
# ============================================================

print("=" * 65)
print("NutriVision AI - Prediction Visualization")
print("=" * 65)

print("Device:", DEVICE)


# ============================================================
# LOAD CLASS MAPPING
# ============================================================

with open(CLASS_MAPPING_PATH, "r") as f:
    class_mapping = json.load(f)

# Convert mapping into index -> class name
if all(str(k).isdigit() for k in class_mapping.keys()):
    idx_to_class = {
        int(k): v for k, v in class_mapping.items()
    }
else:
    idx_to_class = {
        int(v): k for k, v in class_mapping.items()
    }

NUM_CLASSES = len(idx_to_class)

print("Classes loaded:", NUM_CLASSES)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading EfficientNet-B0...")

model = models.efficientnet_b0(
    weights=None
)

# Same classifier structure used during training
model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    NUM_CLASSES
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

# Handle checkpoint format
if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
elif "state_dict" in checkpoint:
    model.load_state_dict(checkpoint["state_dict"])
else:
    model.load_state_dict(checkpoint)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")


# ============================================================
# IMAGE TRANSFORMATION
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
# GET IMAGES
# ============================================================

image_files = []

for filename in os.listdir(DATASET_PATH):

    # Ignore Mac metadata files
    if filename.startswith("._"):
        continue

    if filename == ".DS_Store":
        continue

    full_path = os.path.join(DATASET_PATH, filename)

    if os.path.isfile(full_path):
        image_files.append(full_path)


image_files = sorted(image_files)[:NUM_IMAGES]

print("\nImages selected:", len(image_files))


# ============================================================
# PREDICTION
# ============================================================

results = []

print("\n" + "=" * 65)
print("PREDICTIONS")
print("=" * 65)

for i, image_path in enumerate(image_files):

    try:

        image = Image.open(image_path).convert("RGB")

        input_tensor = transform(image)
        input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.to(DEVICE)

        with torch.no_grad():

            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_idx = torch.max(
                probabilities,
                dim=1
            )

        predicted_idx = predicted_idx.item()
        confidence = confidence.item() * 100

        predicted_class = idx_to_class[predicted_idx]

        actual_class = "pav bhaji"

        correct = (
            predicted_class.lower()
            == actual_class.lower()
        )

        results.append({
            "image": image,
            "actual": actual_class,
            "predicted": predicted_class,
            "confidence": confidence,
            "correct": correct
        })

        status = "CORRECT" if correct else "WRONG"

        print(
            f"{i + 1:02d}. "
            f"Actual: {actual_class} | "
            f"Predicted: {predicted_class} | "
            f"Confidence: {confidence:.2f}% | "
            f"{status}"
        )

    except Exception as e:

        print(
            f"{i + 1:02d}. Error processing image: {e}"
        )


# ============================================================
# SUMMARY
# ============================================================

correct_count = sum(
    1 for r in results if r["correct"]
)

total_count = len(results)

accuracy = (
    correct_count / total_count * 100
    if total_count > 0
    else 0
)

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)

print("Total images tested :", total_count)
print("Correct predictions :", correct_count)
print("Wrong predictions   :", total_count - correct_count)
print(f"Accuracy            : {accuracy:.2f}%")


# ============================================================
# VISUALIZATION
# ============================================================

if len(results) > 0:

    columns = 4
    rows = int(np.ceil(len(results) / columns))

    plt.figure(
        figsize=(16, rows * 4)
    )

    for i, result in enumerate(results):

        plt.subplot(
            rows,
            columns,
            i + 1
        )

        plt.imshow(result["image"])

        plt.axis("off")

        predicted = result["predicted"]
        confidence = result["confidence"]

        if result["correct"]:

            title = (
                f"Actual: Pav Bhaji\n"
                f"Predicted: {predicted}\n"
                f"Confidence: {confidence:.2f}%"
            )

        else:

            title = (
                f"Actual: Pav Bhaji\n"
                f"Predicted: {predicted}\n"
                f"Confidence: {confidence:.2f}%\n"
                f"WRONG"
            )

        plt.title(
            title,
            fontsize=10
        )

    plt.suptitle(
        f"NutriVision AI - Pav Bhaji Prediction Results\n"
        f"Accuracy: {accuracy:.2f}% ({correct_count}/{total_count})",
        fontsize=16
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    plt.savefig(
        OUTPUT_PATH,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("\nVisualization saved at:")
    print(OUTPUT_PATH)


print("\n" + "=" * 65)
print("Test completed.")
print("=" * 65)