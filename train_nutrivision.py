import os
import json
import random
import signal
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\khana"

OUTPUT_DIR = r"C:\Users\91895\Downloads\NutriVision_dataset\nutrivision_model"

# ------------------------------------------------------------
# First prototype: 20 food classes
# ------------------------------------------------------------

SELECTED_CLASSES = [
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
    "vada pav",
]

# ------------------------------------------------------------
# CPU-friendly prototype settings
# ------------------------------------------------------------

MAX_IMAGES_PER_CLASS = 500

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 2

LEARNING_RATE = 0.0001

# Save checkpoint after this many batches
CHECKPOINT_EVERY_BATCHES = 100

NUM_WORKERS = 0

SEED = 42


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 3. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 4. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("NutriVision AI - Training v2")
print("=" * 70)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )
else:
    print("GPU: Not available - using CPU")

print()


# ============================================================
# 5. CHECK DATASET
# ============================================================

print("Checking dataset...")

if not os.path.exists(DATASET_PATH):

    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_PATH}"
    )


available_classes = set(
    name
    for name in os.listdir(DATASET_PATH)
    if os.path.isdir(
        os.path.join(DATASET_PATH, name)
    )
)


missing_classes = [
    cls
    for cls in SELECTED_CLASSES
    if cls not in available_classes
]


if missing_classes:

    raise ValueError(
        "These classes were not found:\n"
        + "\n".join(missing_classes)
    )


print(
    f"All {len(SELECTED_CLASSES)} selected classes found."
)

print()


# ============================================================
# 6. COLLECT IMAGE FILES
# ============================================================

print("Collecting images...")

image_paths = []

labels = []

class_to_index = {
    class_name: index
    for index, class_name
    in enumerate(SELECTED_CLASSES)
}


for class_name in SELECTED_CLASSES:

    class_path = os.path.join(
        DATASET_PATH,
        class_name
    )

    files = []

    for filename in os.listdir(class_path):

        # Ignore macOS metadata
        if filename.startswith("._"):
            continue

        if filename == ".DS_Store":
            continue

        filepath = os.path.join(
            class_path,
            filename
        )

        if not os.path.isfile(filepath):
            continue

        files.append(filepath)


    # Shuffle before taking subset
    random.shuffle(files)

    # Limit number of images per class
    selected_files = files[
        :MAX_IMAGES_PER_CLASS
    ]


    print(
        f"{class_name:20s} "
        f"available={len(files):5d} "
        f"selected={len(selected_files):4d}"
    )


    image_paths.extend(
        selected_files
    )

    labels.extend(
        [class_to_index[class_name]]
        * len(selected_files)
    )


print()

print(
    "Total selected images:",
    len(image_paths)
)

print(
    "Total classes:",
    len(SELECTED_CLASSES)
)

print()


# ============================================================
# 7. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("Creating dataset split...")


train_paths, temp_paths, train_labels, temp_labels = (
    train_test_split(
        image_paths,
        labels,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=SEED,
        stratify=labels
    )
)


# Remaining 30% → 15% validation + 15% test
# Therefore split the temporary set 50/50

val_paths, test_paths, val_labels, test_labels = (
    train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels
    )
)


print(
    "Training images:",
    len(train_paths)
)

print(
    "Validation images:",
    len(val_paths)
)

print(
    "Testing images:",
    len(test_paths)
)

print()


# ============================================================
# 8. CUSTOM DATASET
# ============================================================

class KhanaDataset(Dataset):

    def __init__(
        self,
        image_paths,
        labels,
        transform=None
    ):

        self.image_paths = image_paths

        self.labels = labels

        self.transform = transform


    def __len__(self):

        return len(self.image_paths)


    def __getitem__(self, index):

        image_path = self.image_paths[index]

        label = self.labels[index]


        try:

            image = Image.open(
                image_path
            ).convert("RGB")

        except Exception as e:

            raise RuntimeError(
                f"\nCould not open image:\n"
                f"{image_path}\n"
                f"Error: {e}"
            )


        if self.transform:

            image = self.transform(image)


        return image, label


# ============================================================
# 9. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


validation_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# 10. DATASETS
# ============================================================

train_dataset = KhanaDataset(
    train_paths,
    train_labels,
    train_transform
)


val_dataset = KhanaDataset(
    val_paths,
    val_labels,
    validation_transform
)


test_dataset = KhanaDataset(
    test_paths,
    test_labels,
    validation_transform
)


# ============================================================
# 11. DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


print(
    "Batches per training epoch:",
    len(train_loader)
)

print()


# ============================================================
# 12. LOAD EFFICIENTNET-B0
# ============================================================

print("Loading EfficientNet-B0...")


weights = models.EfficientNet_B0_Weights.DEFAULT


model = models.efficientnet_b0(
    weights=weights
)


# Replace final classification layer

num_features = (
    model.classifier[1].in_features
)


model.classifier[1] = nn.Linear(
    num_features,
    len(SELECTED_CLASSES)
)


model = model.to(DEVICE)


print("Model loaded.")

print()


# ============================================================
# 13. LOSS + OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 14. CHECKPOINT PATHS
# ============================================================

CHECKPOINT_PATH = os.path.join(
    OUTPUT_DIR,
    "latest_checkpoint.pth"
)


BEST_MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "best_model.pth"
)


CLASS_MAPPING_PATH = os.path.join(
    OUTPUT_DIR,
    "class_mapping.json"
)


HISTORY_PATH = os.path.join(
    OUTPUT_DIR,
    "training_history.json"
)


CONFUSION_MATRIX_PATH = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.npy"
)


# ============================================================
# 15. SAVE CLASS MAPPING
# ============================================================

with open(
    CLASS_MAPPING_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        class_to_index,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 16. CHECKPOINT VARIABLES
# ============================================================

start_epoch = 0

best_val_accuracy = 0.0

training_history = []


# ============================================================
# 17. RESUME CHECKPOINT
# ============================================================

if os.path.exists(CHECKPOINT_PATH):

    print("=" * 70)
    print("CHECKPOINT FOUND")
    print("=" * 70)

    print(
        "Loading previous training state..."
    )


    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )


    model.load_state_dict(
        checkpoint["model_state"]
    )


    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )


    start_epoch = (
        checkpoint["epoch"] + 1
    )


    best_val_accuracy = checkpoint.get(
        "best_val_accuracy",
        0.0
    )


    training_history = checkpoint.get(
        "training_history",
        []
    )


    print(
        "Resuming from epoch:",
        start_epoch + 1
    )


    print(
        "Best validation accuracy:",
        best_val_accuracy
    )


    print()


# ============================================================
# 18. SAVE CHECKPOINT FUNCTION
# ============================================================

def save_checkpoint(
    epoch,
    batch_index,
    best_accuracy,
    history
):

    checkpoint = {

        "epoch": epoch,

        "batch": batch_index,

        "model_state": model.state_dict(),

        "optimizer_state": optimizer.state_dict(),

        "best_val_accuracy": best_accuracy,

        "training_history": history,

        "class_mapping": class_to_index,

        "selected_classes": SELECTED_CLASSES,

        "seed": SEED

    }


    torch.save(
        checkpoint,
        CHECKPOINT_PATH
    )


# ============================================================
# 19. VALIDATION FUNCTION
# ============================================================

def validate():

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )


            running_loss += loss.item()


            predictions = (
                outputs.argmax(dim=1)
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += labels.size(0)


    loss = (
        running_loss
        / len(val_loader)
    )


    accuracy = (
        correct / total
    )


    return loss, accuracy


# ============================================================
# 20. TRAINING
# ============================================================

print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

print()

try:

    for epoch in range(
        start_epoch,
        EPOCHS
    ):

        print(
            f"Epoch {epoch + 1}/{EPOCHS}"
        )


        model.train()


        running_loss = 0.0

        correct = 0

        total = 0


        for batch_index, (
            images,
            labels
        ) in enumerate(
            train_loader
        ):

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )


            optimizer.zero_grad()


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )


            loss.backward()


            optimizer.step()


            running_loss += (
                loss.item()
            )


            predictions = (
                outputs.argmax(dim=1)
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += labels.size(0)


            # --------------------------------------------
            # Progress every 100 batches
            # --------------------------------------------

            if (
                (batch_index + 1)
                % CHECKPOINT_EVERY_BATCHES
                == 0
            ):

                train_accuracy = (
                    correct / total
                )


                print(
                    f"  Batch "
                    f"{batch_index + 1}/"
                    f"{len(train_loader)} | "
                    f"Loss: "
                    f"{loss.item():.4f} | "
                    f"Accuracy: "
                    f"{train_accuracy:.4f}"
                )


                save_checkpoint(
                    epoch,
                    batch_index,
                    best_val_accuracy,
                    training_history
                )


                print(
                    "  Checkpoint saved."
                )


        # --------------------------------------------
        # Epoch statistics
        # --------------------------------------------

        train_loss = (
            running_loss
            / len(train_loader)
        )


        train_accuracy = (
            correct / total
        )


        # --------------------------------------------
        # Validation
        # --------------------------------------------

        val_loss, val_accuracy = (
            validate()
        )


        print()

        print(
            f"Train Loss: "
            f"{train_loss:.4f} | "
            f"Train Accuracy: "
            f"{train_accuracy:.4f}"
        )


        print(
            f"Val Loss: "
            f"{val_loss:.4f} | "
            f"Val Accuracy: "
            f"{val_accuracy:.4f}"
        )


        # --------------------------------------------
        # Store history
        # --------------------------------------------

        epoch_record = {

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy

        }


        training_history.append(
            epoch_record
        )


        # --------------------------------------------
        # Save history
        # --------------------------------------------

        with open(
            HISTORY_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                training_history,
                f,
                indent=4
            )


        # --------------------------------------------
        # Save best model
        # --------------------------------------------

        if (
            val_accuracy
            > best_val_accuracy
        ):

            best_val_accuracy = (
                val_accuracy
            )


            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )


            print(
                "Best model saved."
            )


        # --------------------------------------------
        # Save epoch checkpoint
        # --------------------------------------------

        save_checkpoint(
            epoch,
            len(train_loader),
            best_val_accuracy,
            training_history
        )


        print()

except KeyboardInterrupt:

    print()
    print("=" * 70)
    print("TRAINING INTERRUPTED")
    print("=" * 70)

    print(
        "Latest checkpoint has been saved."
    )

    print(
        "You can run this script again "
        "to resume training."
    )

    print()

    raise SystemExit


# ============================================================
# 21. TESTING
# ============================================================

print("=" * 70)
print("TESTING BEST MODEL")
print("=" * 70)


if not os.path.exists(
    BEST_MODEL_PATH
):

    print(
        "Best model not found."
    )

    print(
        "Testing cannot continue."
    )

    raise SystemExit


model.load_state_dict(
    torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE
    )
)


model.eval()


all_predictions = []

all_labels = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            DEVICE
        )


        outputs = model(images)


        predictions = (
            outputs.argmax(dim=1)
        )


        all_predictions.extend(
            predictions.cpu().numpy()
        )


        all_labels.extend(
            labels.numpy()
        )


# ============================================================
# 22. TEST ACCURACY
# ============================================================

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
)


print()

print(
    f"Test Accuracy: "
    f"{test_accuracy:.4f}"
)


# ============================================================
# 23. CLASSIFICATION REPORT
# ============================================================

print()

print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=SELECTED_CLASSES,
    zero_division=0
)


print(report)


# ============================================================
# 24. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)


np.save(
    CONFUSION_MATRIX_PATH,
    cm
)


# ============================================================
# 25. FINAL SUMMARY
# ============================================================

print()

print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print()

print(
    "Best model:"
)

print(
    BEST_MODEL_PATH
)

print()

print(
    "Latest checkpoint:"
)

print(
    CHECKPOINT_PATH
)

print()

print(
    "Class mapping:"
)

print(
    CLASS_MAPPING_PATH
)

print()

print(
    "Training history:"
)

print(
    HISTORY_PATH
)

print()

print(
    "Confusion matrix:"
)

print(
    CONFUSION_MATRIX_PATH
)

print()

print(
    "Best validation accuracy:",
    f"{best_val_accuracy:.4f}"
)

print(
    "Test accuracy:",
    f"{test_accuracy:.4f}"
)

print()

print("=" * 70)
print("NutriVision training finished successfully.")
print("=" * 70)