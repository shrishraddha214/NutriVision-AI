import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ============================================================
# NutriVision - Pav Bhaji Practical Test
# ============================================================

BASE_DIR = r"C:\Users\91895\Downloads\NutriVision_dataset"
MODEL_DIR = os.path.join(BASE_DIR, "nutrivision_model")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASS_MAPPING_PATH = os.path.join(MODEL_DIR, "class_mapping.json")

DATASET_PATH = os.path.join(
    BASE_DIR,
    "khana",
    "pav bhaji"
)

NUM_TEST_IMAGES = 10

# ------------------------------------------------------------
# Device
# ------------------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("NutriVision AI - Pav Bhaji Practical Test")
print("=" * 65)

print(f"Device: {device}")

# ------------------------------------------------------------
# Load class mapping
# ------------------------------------------------------------

with open(CLASS_MAPPING_PATH, "r") as f:
    class_mapping = json.load(f)

if all(str(k).isdigit() for k in class_mapping.keys()):

    idx_to_class = {
        int(k): v
        for k, v in class_mapping.items()
    }

else:

    idx_to_class = {
        int(v): k
        for k, v in class_mapping.items()
    }

NUM_CLASSES = len(idx_to_class)

print(f"Classes loaded: {NUM_CLASSES}")

# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------

print("\nLoading EfficientNet-B0...")

model = models.efficientnet_b0(weights=None)

num_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    num_features,
    NUM_CLASSES
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    model.load_state_dict(checkpoint)

model = model.to(device)
model.eval()

print("Model loaded successfully.")

# ------------------------------------------------------------
# Image preprocessing
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------------------------------------------
# Find real images
# ------------------------------------------------------------

image_files = []

for filename in os.listdir(DATASET_PATH):

    # Ignore Mac metadata
    if filename.startswith("._"):
        continue

    if filename == ".DS_Store":
        continue

    full_path = os.path.join(
        DATASET_PATH,
        filename
    )

    if os.path.isfile(full_path):
        image_files.append(full_path)

image_files.sort()

# Take first 10 images
image_files = image_files[:NUM_TEST_IMAGES]

print(f"\nImages selected: {len(image_files)}")

if len(image_files) == 0:
    print("ERROR: No images found.")
    exit()

# ------------------------------------------------------------
# Test images
# ------------------------------------------------------------

correct = 0
total = 0

print("\n" + "=" * 65)
print("TEST RESULTS")
print("=" * 65)

for i, image_path in enumerate(image_files, start=1):

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

        input_tensor = transform(
            image
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

        predicted_index = prediction.item()

        predicted_class = idx_to_class[
            predicted_index
        ]

        confidence_value = (
            confidence.item() * 100
        )

        total += 1

        if predicted_class.lower() == "pav bhaji":
            correct += 1
            result = "CORRECT"
        else:
            result = "WRONG"

        print(
            f"\n{i:02d}. "
            f"Actual: Pav Bhaji | "
            f"Predicted: {predicted_class} | "
            f"Confidence: {confidence_value:.2f}% | "
            f"{result}"
        )

    except Exception as e:

        print(
            f"\n{i:02d}. ERROR: {e}"
        )

# ------------------------------------------------------------
# Final result
# ------------------------------------------------------------

if total > 0:

    accuracy = (
        correct / total
    ) * 100

else:

    accuracy = 0

print("\n" + "=" * 65)
print("PAV BHAJI TEST SUMMARY")
print("=" * 65)

print(f"\nTotal images tested : {total}")
print(f"Correct predictions : {correct}")
print(f"Wrong predictions   : {total - correct}")
print(f"Accuracy            : {accuracy:.2f}%")

print("\n" + "=" * 65)
print("Test completed.")
print("=" * 65)