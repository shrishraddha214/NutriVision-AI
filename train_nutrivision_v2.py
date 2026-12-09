import os
import json
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ============================================================
# PATHS
# ============================================================

BASE_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset"

DATASET_PATH = os.path.join(
    BASE_PATH, "khana"
)

OUTPUT_PATH = os.path.join(
    BASE_PATH, "nutrivision_model_v2"
)

os.makedirs(
    OUTPUT_PATH,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

MAX_IMAGES_PER_CLASS = 1000

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_SIZE = 224
BATCH_SIZE = 16

EPOCHS = 5
LEARNING_RATE = 0.0001

NUM_WORKERS = 0
SEED = 42


# ============================================================
# 20 FOOD CLASSES
# ============================================================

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
    "vada pav"
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")

print("=" * 70)
print("NutriVision AI - MODEL V2")
print("=" * 70)

print("\nDevice:", device)

print(
    "\nTraining configuration:"
)

print(
    f"Images per class : {MAX_IMAGES_PER_CLASS}"
)

print(
    f"Epochs           : {EPOCHS}"
)

print(
    f"Batch size       : {BATCH_SIZE}"
)

print(
    f"Learning rate    : {LEARNING_RATE}"
)


# ============================================================
# DATASET
# ============================================================

class FoodDataset(Dataset):

    def __init__(
        self,
        samples,
        transform=None
    ):

        self.samples = samples

        self.transform = transform


    def __len__(self):

        return len(self.samples)


    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(
                image
            )

        return image, label


# ============================================================
# FIND IMAGES
# ============================================================

print("\nScanning dataset...")


all_samples = []

class_to_index = {
    name: index
    for index, name
    in enumerate(SELECTED_CLASSES)
}


for food_name in SELECTED_CLASSES:

    folder = os.path.join(
        DATASET_PATH,
        food_name
    )

    if not os.path.isdir(folder):

        print(
            f"WARNING: Missing folder: "
            f"{food_name}"
        )

        continue


    files = []

    for filename in os.listdir(folder):

        if filename.startswith("._"):
            continue

        if filename == ".DS_Store":
            continue

        path = os.path.join(
            folder,
            filename
        )

        if not os.path.isfile(path):
            continue

        files.append(path)


    # Shuffle files
    random.shuffle(files)


    # Limit images per class
    files = files[
        :MAX_IMAGES_PER_CLASS
    ]


    label = class_to_index[
        food_name
    ]


    for path in files:

        all_samples.append(
            (
                path,
                label
            )
        )


    print(
        f"{food_name:<20} "
        f"{len(files):>5} images"
    )


print(
    "\nTotal selected images:",
    len(all_samples)
)


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

samples_by_class = {
    i: []
    for i in range(
        len(SELECTED_CLASSES)
    )
}


for sample in all_samples:

    image_path, label = sample

    samples_by_class[
        label
    ].append(sample)


train_samples = []
val_samples = []
test_samples = []


for label in range(
    len(SELECTED_CLASSES)
):

    samples = samples_by_class[
        label
    ]

    random.shuffle(samples)

    total = len(samples)

    train_end = int(
        total * TRAIN_RATIO
    )

    val_end = train_end + int(
        total * VAL_RATIO
    )


    train_samples.extend(
        samples[:train_end]
    )

    val_samples.extend(
        samples[
            train_end:val_end
        ]
    )

    test_samples.extend(
        samples[val_end:]
    )


random.shuffle(train_samples)
random.shuffle(val_samples)
random.shuffle(test_samples)


print("\nDataset split:")

print(
    "Train:",
    len(train_samples)
)

print(
    "Validation:",
    len(val_samples)
)

print(
    "Test:",
    len(test_samples)
)


# ============================================================
# SAVE CLASS MAPPING
# ============================================================

class_mapping_path = os.path.join(
    OUTPUT_PATH,
    "class_mapping.json"
)


with open(
    class_mapping_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        class_to_index,
        file,
        indent=4
    )


# ============================================================
# DATA AUGMENTATION
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.80, 1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=15
    ),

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


val_test_transform = transforms.Compose([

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
# DATA LOADERS
# ============================================================

train_dataset = FoodDataset(
    train_samples,
    train_transform
)

val_dataset = FoodDataset(
    val_samples,
    val_test_transform
)

test_dataset = FoodDataset(
    test_samples,
    val_test_transform
)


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
    "\nTraining batches per epoch:",
    len(train_loader)
)


# ============================================================
# MODEL
# ============================================================

print(
    "\nLoading EfficientNet-B0..."
)


model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)


num_features = (
    model.classifier[1].in_features
)


model.classifier[1] = nn.Linear(
    num_features,
    len(SELECTED_CLASSES)
)


model = model.to(device)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0

    correct = 0

    total = 0


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)


            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels
            )


            total_loss += (
                loss.item()
                * images.size(0)
            )


            predictions = (
                outputs.argmax(
                    dim=1
                )
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += labels.size(0)


    avg_loss = (
        total_loss / total
    )

    accuracy = (
        correct / total
    )


    return avg_loss, accuracy


# ============================================================
# TRAINING
# ============================================================

best_val_accuracy = 0.0

history = []


print("\n")
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(
    EPOCHS
):

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0


    for batch_index, (
        images,
        labels
    ) in enumerate(
        train_loader,
        start=1
    ):

        images = images.to(device)

        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()

        optimizer.step()


        running_loss += (
            loss.item()
            * images.size(0)
        )


        predictions = (
            outputs.argmax(
                dim=1
            )
        )


        correct += (
            predictions == labels
        ).sum().item()


        total += labels.size(0)


        if (
            batch_index % 100 == 0
        ):

            batch_accuracy = (
                correct / total
            ) * 100

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Batch {batch_index}/{len(train_loader)} "
                f"| Loss {loss.item():.4f} "
                f"| Accuracy {batch_accuracy:.2f}%"
            )


    train_loss = (
        running_loss / total
    )

    train_accuracy = (
        correct / total
    )


    val_loss, val_accuracy = (
        evaluate(
            model,
            val_loader
        )
    )


    print("\n" + "-" * 70)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Train Loss      : "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Accuracy  : "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Val Loss        : "
        f"{val_loss:.4f}"
    )

    print(
        f"Val Accuracy    : "
        f"{val_accuracy * 100:.2f}%"
    )

    print("-" * 70)


    history.append({

        "epoch":
            epoch + 1,

        "train_loss":
            train_loss,

        "train_accuracy":
            train_accuracy,

        "val_loss":
            val_loss,

        "val_accuracy":
            val_accuracy

    })


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if (
        val_accuracy
        > best_val_accuracy
    ):

        best_val_accuracy = (
            val_accuracy
        )


        checkpoint_path = os.path.join(
            OUTPUT_PATH,
            "best_model.pth"
        )


        torch.save(

            {
                "model_state_dict":
                    model.state_dict(),

                "epoch":
                    epoch + 1,

                "val_accuracy":
                    val_accuracy,

                "class_names":
                    SELECTED_CLASSES
            },

            checkpoint_path
        )


        print(
            "\n✅ New best model saved."
        )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_path = os.path.join(
    OUTPUT_PATH,
    "training_history.json"
)


with open(
    history_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        history,
        file,
        indent=4
    )


# ============================================================
# FINAL TEST
# ============================================================

print("\n")
print("=" * 70)
print("FINAL TEST")
print("=" * 70)


best_checkpoint = torch.load(
    os.path.join(
        OUTPUT_PATH,
        "best_model.pth"
    ),
    map_location=device
)


model.load_state_dict(
    best_checkpoint[
        "model_state_dict"
    ]
)


test_loss, test_accuracy = (
    evaluate(
        model,
        test_loader
    )
)


print(
    f"\nTest Loss     : "
    f"{test_loss:.4f}"
)

print(
    f"Test Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("MODEL V2 TRAINING COMPLETE")
print("=" * 70)

print(
    f"\nBest Validation Accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"\nModel saved at:"
)

print(
    os.path.join(
        OUTPUT_PATH,
        "best_model.pth"
    )
)

print("\nDo NOT replace the old model yet.")
print("First test Model V2 properly.")