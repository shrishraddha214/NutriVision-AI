import os
import csv

DATASET_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\khana"

results = []

for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path) or class_name.startswith("."):
        continue

    count = 0

    for filename in os.listdir(class_path):

        file_path = os.path.join(class_path, filename)

        if os.path.isfile(file_path) and not filename.startswith("._") and filename != ".DS_Store":
            count += 1

    results.append((class_name, count))

results.sort(key=lambda x: x[1])

print("\nCLASS DISTRIBUTION")
print("=" * 40)

for class_name, count in results:
    print(f"{class_name:<25} {count}")

print("=" * 40)
print(f"Number of classes: {len(results)}")
print(f"Total images: {sum(count for _, count in results)}")
print(f"Minimum class: {results[0]}")
print(f"Maximum class: {results[-1]}")

# Save CSV
with open("class_distribution.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["food_class", "image_count"])
    writer.writerows(results)

print("\nSaved: class_distribution.csv")