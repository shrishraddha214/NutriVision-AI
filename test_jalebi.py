import os
import json
import torch

from PIL import Image
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\91895\Downloads\NutriVision_dataset"
MODEL_DIR = os.path.join(BASE_DIR, "nutrivision_model")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASS_MAPPING_PATH = os.path.join(MODEL_DIR, "class_mapping.json")

DATASET_PATH = os.path.join(BASE_DIR, "khana", "jalebi")

NUM_TEST_IMAGES = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 65)
print("NutriVision AI - Jalebi Practical Test")
print("=" * 65)

print("Device:", DEVICE)


# ============================================================
# LOAD CLASS MAPPING
# ============================================================

with open(CLASS_MAPPING_PATH, "r") as f:
    class_mapping = json.load(f)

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

model = models.efficientnet_b0(weights=None)

model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    NUM_CLASSES
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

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
# SELECT IMAGES
# ============================================================

image_files = []

for filename in os.listdir(DATASET_PATH):

    # Ignore Mac metadata files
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

image_files = sorted(image_files)[:NUM_TEST_IMAGES]

print("\nImages selected:", len(image_files))


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 65)
print("TEST RESULTS")
print("=" * 65)

correct_count = 0

for i, image_path in enumerate(image_files):

    image = Image.open(
        image_path
    ).convert("RGB")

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

    actual_class = "jalebi"

    correct = (
        predicted_class.lower()
        == actual_class.lower()
    )

    if correct:
        correct_count += 1
        status = "CORRECT"
    else:
        status = "WRONG"

    print(
        f"\n{i + 1:02d}. "
        f"Actual: Jalebi | "
        f"Predicted: {predicted_class} | "
        f"Confidence: {confidence:.2f}% | "
        f"{status}"
    )


# ============================================================
# SUMMARY
# ============================================================

total = len(image_files)
wrong_count = total - correct_count

accuracy = (
    correct_count / total * 100
    if total > 0
    else 0
)

print("\n" + "=" * 65)
print("JALEBI TEST SUMMARY")
print("=" * 65)

print("Total images tested :", total)
print("Correct predictions :", correct_count)
print("Wrong predictions   :", wrong_count)
print(f"Accuracy            : {accuracy:.2f}%")

print("\n" + "=" * 65)
print("Test completed.")
print("=" * 65)