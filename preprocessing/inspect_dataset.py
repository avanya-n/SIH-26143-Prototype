
from pathlib import Path

# Dataset location
dataset_path = Path("data/raw/oilspill-detection-dataset")

print("================================")
print(" TERRAWATCH AI DATASET INSPECTION")
print("================================")

if not dataset_path.exists():
    print("Dataset folder not found!")
else:
    print("Dataset found successfully!")

    print("\nDataset folders and files:")

    for item in dataset_path.iterdir():
        print(item.name)

    # Check train, validation and test files
    splits_path = dataset_path / "splits"

    if splits_path.exists():
        print("\nDataset split files:")

        for item in splits_path.iterdir():
            print(item.name)

print("\nInspection completed!")
