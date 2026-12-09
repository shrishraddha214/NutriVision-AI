import os
from PIL import Image
from collections import Counter

# ============================================================
# NUTRIVISION - KHANA DATASET INSPECTION
# ============================================================

DATASET_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\khana"

# Image extensions are NOT reliable for this dataset,
# so we will try to open files using PIL instead.
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

total_files = 0
valid_images = 0
invalid_files = 0

class_counts = Counter()
image_sizes = Counter()
invalid_examples = []

print("=" * 60)
print("NUTRIVISION - KHANA DATASET INSPECTION")
print("=" * 60)

# ------------------------------------------------------------
# Check dataset folder
# ------------------------------------------------------------

if not os.path.exists(DATASET_PATH):
    print("\nERROR: Dataset folder not found!")
    print(DATASET_PATH)
    exit()

print(f"\nDataset path:\n{DATASET_PATH}")

# ------------------------------------------------------------
# Find class folders
# ------------------------------------------------------------

classes = []

for item in os.listdir(DATASET_PATH):
    item_path = os.path.join(DATASET_PATH, item)

    if os.path.isdir(item_path) and not item.startswith("."):
        classes.append(item)

classes.sort()

print(f"\nNumber of class folders: {len(classes)}")

print("\nClasses:")
for i, class_name in enumerate(classes, start=1):
    print(f"{i:02d}. {class_name}")

# ------------------------------------------------------------
# Inspect images
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SCANNING IMAGES...")
print("=" * 60)

for class_name in classes:

    class_path = os.path.join(DATASET_PATH, class_name)

    class_valid = 0
    class_invalid = 0

    for filename in os.listdir(class_path):

        file_path = os.path.join(class_path, filename)

        if not os.path.isfile(file_path):
            continue

        # Ignore macOS metadata files
        if filename.startswith("._") or filename == ".DS_Store":
            continue

        total_files += 1

        try:
            # Open actual file content, regardless of extension
            with Image.open(file_path) as img:

                # Verify image integrity
                img.verify()

            # Open again because verify() closes the image
            with Image.open(file_path) as img:
                width, height = img.size

            valid_images += 1
            class_valid += 1

            class_counts[class_name] += 1
            image_sizes[(width, height)] += 1

        except Exception:
            invalid_files += 1
            class_invalid += 1

            if len(invalid_examples) < 20:
                invalid_examples.append(file_path)

    print(
        f"{class_name:<25} "
        f"Valid: {class_valid:<6} "
        f"Invalid: {class_invalid}"
    )

# ------------------------------------------------------------
# Final results
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print(f"\nClass folders       : {len(classes)}")
print(f"Files inspected     : {total_files}")
print(f"Valid images        : {valid_images}")
print(f"Invalid files       : {invalid_files}")

# ------------------------------------------------------------
# Class distribution
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

for class_name, count in class_counts.most_common():
    print(f"{class_name:<25} {count}")

# ------------------------------------------------------------
# Image dimensions
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MOST COMMON IMAGE DIMENSIONS")
print("=" * 60)

for (width, height), count in image_sizes.most_common(15):
    print(f"{width} x {height} : {count}")

# ------------------------------------------------------------
# Invalid examples
# ------------------------------------------------------------

if invalid_examples:

    print("\n" + "=" * 60)
    print("EXAMPLE INVALID FILES")
    print("=" * 60)

    for file_path in invalid_examples:
        print(file_path)

else:
    print("\nNo invalid image files found.")

print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)