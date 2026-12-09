import os
import json
import random
import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image, ImageFile

from torchvision import transforms, models
from torchvision.models import EfficientNet_B0_Weights


# ============================================================
# IMPORTANT: ALLOW TRUNCATED JPEG FILES
# ============================================================

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# CONFIG
# ============================================================

BASE = Path(
    r"C:\Users\91895\Downloads\NutriVision_dataset"
)

DATA_DIR = BASE / "khana"
MODEL_DIR = BASE / "model"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BEST_MODEL = (
    MODEL_DIR /
    "best_model_80.pth"
)

CLASS_MAPPING = (
    MODEL_DIR /
    "class_mapping_80.json"
)

IMAGE_SIZE = 224

BATCH_SIZE = 16

NUM_EPOCHS = 10

# Resume training from the latest completed checkpoint (Epoch 4)
# Epoch 5 will be the next epoch to run.
RESUME_FROM_EPOCH = 4

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("NutriVision - EfficientNet-B0 80-Class Training")
print("=" * 70)

print(f"Device: {device}")

if torch.cuda.is_available():

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

else:

    print(
        "GPU not detected. Training will use CPU."
    )

print(
    f"Dataset: {DATA_DIR}"
)

print()


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.75, 1.0)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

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


eval_transform = transforms.Compose([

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
# CUSTOM DATASET
# ============================================================

class KhanaDataset(Dataset):

    def __init__(
        self,
        root_dir,
        transform=None
    ):

        self.root_dir = Path(root_dir)

        self.transform = transform

        self.classes = sorted(
            [
                folder.name
                for folder in self.root_dir.iterdir()
                if folder.is_dir()
            ]
        )

        self.class_to_idx = {
            name: index
            for index, name
            in enumerate(self.classes)
        }

        self.samples = []

        print(
            "\nScanning dataset..."
        )

        for class_name in self.classes:

            class_dir = (
                self.root_dir /
                class_name
            )

            class_count = 0

            for file_path in class_dir.iterdir():

                if not file_path.is_file():

                    continue

                # No extension check.
                # Khana images are extensionless JPEGs.

                try:

                    with Image.open(
                        file_path
                    ) as img:

                        img.verify()

                    self.samples.append(
                        (
                            str(file_path),
                            self.class_to_idx[
                                class_name
                            ]
                        )
                    )

                    class_count += 1

                except Exception:

                    # Skip files that cannot be verified.
                    continue

            print(
                f"{class_name:<25} : "
                f"{class_count}"
            )

        print(
            "\nDataset scan complete."
        )


    def __len__(self):

        return len(self.samples)


    def __getitem__(
        self,
        index
    ):

        image_path, label = (
            self.samples[index]
        )

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

            if self.transform:

                image = self.transform(
                    image
                )

            return image, label

        except Exception as e:

            print(
                f"\nWARNING: Could not load:"
            )

            print(
                image_path
            )

            print(
                f"Error: {e}"
            )

            # Try another image instead of
            # crashing the complete training.

            new_index = (
                (index + 1)
                % len(self.samples)
            )

            return self.__getitem__(
                new_index
            )


# ============================================================
# LOAD DATASET
# ============================================================

if not DATA_DIR.exists():

    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_DIR}"
    )


full_dataset = KhanaDataset(
    DATA_DIR,
    train_transform
)


num_classes = len(
    full_dataset.classes
)

total_images = len(
    full_dataset
)


print(
    "\n" + "=" * 70
)

print(
    "DATASET SUMMARY"
)

print(
    "=" * 70
)

print(
    f"Classes found : {num_classes}"
)

print(
    f"Total images  : {total_images}"
)


# ============================================================
# VERIFY 80 CLASSES
# ============================================================

if num_classes != 80:

    raise ValueError(
        f"\nExpected 80 classes "
        f"but found {num_classes}."
    )

print(
    "\n80 classes successfully detected."
)


# ============================================================
# CLASS MAPPING
# ============================================================

class_mapping = {

    str(index): class_name

    for index, class_name
    in enumerate(
        full_dataset.classes
    )
}


with open(
    CLASS_MAPPING,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        class_mapping,
        f,
        indent=4,
        ensure_ascii=False
    )


print(
    "\nClass mapping saved:"
)

print(
    CLASS_MAPPING
)


# ============================================================
# CREATE SHUFFLED INDICES
# ============================================================

indices = list(
    range(total_images)
)

random.Random(SEED).shuffle(
    indices
)


# ============================================================
# SPLIT INDICES
# ============================================================

train_end = int(
    TRAIN_RATIO *
    total_images
)

val_end = (
    train_end +
    int(
        VAL_RATIO *
        total_images
    )
)


train_indices = (
    indices[:train_end]
)

val_indices = (
    indices[
        train_end:val_end
    ]
)

test_indices = (
    indices[val_end:]
)


print(
    "\n" + "=" * 70
)

print(
    "DATASET SPLIT"
)

print(
    "=" * 70
)

print(
    f"Train      : "
    f"{len(train_indices)}"
)

print(
    f"Validation : "
    f"{len(val_indices)}"
)

print(
    f"Test       : "
    f"{len(test_indices)}"
)


# ============================================================
# SUBSET DATASET
# ============================================================

class ImageSubset(Dataset):

    def __init__(
        self,
        base_dataset,
        indices,
        transform
    ):

        self.base_dataset = (
            base_dataset
        )

        self.indices = indices

        self.transform = transform


    def __len__(self):

        return len(self.indices)


    def __getitem__(
        self,
        index
    ):

        real_index = (
            self.indices[index]
        )

        image_path, label = (
            self.base_dataset.samples[
                real_index
            ]
        )

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

            image = self.transform(
                image
            )

            return image, label

        except Exception:

            # If a bad image somehow survives,
            # load another sample.

            next_index = (
                (index + 1)
                % len(self.indices)
            )

            return self.__getitem__(
                next_index
            )


# ============================================================
# CREATE TRAIN / VAL / TEST DATASETS
# ============================================================

train_dataset = ImageSubset(
    full_dataset,
    train_indices,
    train_transform
)

val_dataset = ImageSubset(
    full_dataset,
    val_indices,
    eval_transform
)

test_dataset = ImageSubset(
    full_dataset,
    test_indices,
    eval_transform
)


# ============================================================
# DATALOADERS
# ============================================================

# Windows + CPU:
# 0 is safest.

num_workers = 0


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=False
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=False
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=False
)


# ============================================================
# LOAD EFFICIENTNET-B0
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "Loading EfficientNet-B0..."
)

print(
    "=" * 70
)


weights = (
    EfficientNet_B0_Weights.DEFAULT
)


model = models.efficientnet_b0(
    weights=weights
)


# ============================================================
# CHANGE CLASSIFIER
# ============================================================

in_features = (
    model.classifier[1].in_features
)


model.classifier[1] = nn.Linear(
    in_features,
    num_classes
)


model = model.to(device)


# ============================================================
# RESUME FROM LATEST CHECKPOINT
# ============================================================

if not BEST_MODEL.exists():
    raise FileNotFoundError(
        f"Latest checkpoint not found:\n{BEST_MODEL}"
    )

print()
print("=" * 70)
print("LOADING LATEST CHECKPOINT (EXPECTED: EPOCH 4)")
print("=" * 70)

resume_checkpoint = torch.load(
    BEST_MODEL,
    map_location=device
)

model.load_state_dict(
    resume_checkpoint["model_state_dict"]
)

print("✓ Latest checkpoint model loaded successfully")
print(f"✓ Validation Accuracy: "
      f"{resume_checkpoint.get('best_val_accuracy', 0.0):.2f}%")
print(f"✓ Checkpoint: {BEST_MODEL}")


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


# ============================================================
# SCHEDULER
# ============================================================

scheduler = (
    torch.optim.lr_scheduler
    .ReduceLROnPlateau(

        optimizer,

        mode="max",

        factor=0.5,

        patience=2
    )
)


# ============================================================
# TRAIN FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader
):

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0


    for batch_index, (
        images,
        labels
    ) in enumerate(loader):

        images = images.to(
            device
        )

        labels = labels.to(
            device
        )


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


        total += (
            labels.size(0)
        )


        if (
            batch_index + 1
        ) % 100 == 0:

            print(
                f"  Batch "
                f"{batch_index + 1}/"
                f"{len(loader)}"
            )


    loss_value = (
        running_loss /
        total
    )


    accuracy = (
        100.0 *
        correct /
        total
    )


    return (
        loss_value,
        accuracy
    )


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(
    model,
    loader
):

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )


            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels
            )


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


            total += (
                labels.size(0)
            )


    loss_value = (
        running_loss /
        total
    )


    accuracy = (
        100.0 *
        correct /
        total
    )


    return (
        loss_value,
        accuracy
    )


# ============================================================
# TRAINING
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "STARTING TRAINING"
)

print(
    "=" * 70
)

print(
    f"Epochs       : {NUM_EPOCHS}"
)

print(
    f"Resuming from: Epoch {RESUME_FROM_EPOCH + 1}"
)

print(
    f"Batch size   : {BATCH_SIZE}"
)

print(
    f"Image size   : "
    f"{IMAGE_SIZE}x{IMAGE_SIZE}"
)

print(
    f"Learning rate: "
    f"{LEARNING_RATE}"
)


# Keep the checkpoint validation accuracy as the current best.
# This prevents a weaker Epoch 5 model from overwriting the best checkpoint.
best_val_accuracy = float(
    resume_checkpoint.get("best_val_accuracy", 0.0)
)

# Epochs 1-4 are already complete. Continue with Epoch 5.
for epoch in range(
    RESUME_FROM_EPOCH,
    NUM_EPOCHS
):

    print(
        "\n" + "-" * 70
    )

    print(
        f"Epoch "
        f"{epoch + 1}/"
        f"{NUM_EPOCHS}"
    )

    print(
        "-" * 70
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_loss, train_accuracy = (
        train_one_epoch(
            model,
            train_loader
        )
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    val_loss, val_accuracy = (
        evaluate(
            model,
            val_loader
        )
    )


    # --------------------------------------------------------
    # LR SCHEDULER
    # --------------------------------------------------------

    scheduler.step(
        val_accuracy
    )


    current_lr = (
        optimizer
        .param_groups[0]["lr"]
    )


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print()

    print(
        f"Train Loss : "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Acc  : "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Val Loss   : "
        f"{val_loss:.4f}"
    )

    print(
        f"Val Acc    : "
        f"{val_accuracy:.2f}%"
    )

    print(
        f"Learning Rate: "
        f"{current_lr:.7f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if (
        val_accuracy >
        best_val_accuracy
    ):

        best_val_accuracy = (
            val_accuracy
        )


        torch.save(

            {
                "model_state_dict":
                    model.state_dict(),

                "num_classes":
                    num_classes,

                "class_names":
                    full_dataset.classes,

                "image_size":
                    IMAGE_SIZE,

                "best_val_accuracy":
                    best_val_accuracy
            },

            BEST_MODEL
        )


        print(
            "\n✓ BEST MODEL SAVED"
        )

        print(
            f"Validation Accuracy: "
            f"{best_val_accuracy:.2f}%"
        )

        print(
            f"Saved to: "
            f"{BEST_MODEL}"
        )


# ============================================================
# LOAD BEST MODEL
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "Loading best model..."
)

print(
    "=" * 70
)


checkpoint = torch.load(
    BEST_MODEL,
    map_location=device
)


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)


# ============================================================
# FINAL TEST
# ============================================================

print(
    "\nEvaluating on TEST set..."
)


test_loss, test_accuracy = (
    evaluate(
        model,
        test_loader
    )
)


# ============================================================
# FINAL RESULTS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "FINAL RESULTS"
)

print(
    "=" * 70
)

print(
    f"Classes        : "
    f"{num_classes}"
)

print(
    f"Total images   : "
    f"{total_images}"
)

print(
    f"Train images   : "
    f"{len(train_dataset)}"
)

print(
    f"Validation     : "
    f"{len(val_dataset)}"
)

print(
    f"Test images    : "
    f"{len(test_dataset)}"
)

print(
    f"\nBest Validation Accuracy:"
    f" {best_val_accuracy:.2f}%"
)

print(
    f"Final Test Accuracy:"
    f" {test_accuracy:.2f}%"
)

print(
    "\nBest model:"
)

print(
    BEST_MODEL
)

print(
    "\nClass mapping:"
)

print(
    CLASS_MAPPING
)

print(
    "\n" + "=" * 70
)

print(
    "TRAINING COMPLETED SUCCESSFULLY"
)

print(
    "=" * 70
)