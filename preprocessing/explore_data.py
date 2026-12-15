
from pathlib import Path
import pandas as pd

# Dataset location
base = Path("data/raw/oilspill-detection-dataset")

print("\n========== TERRAWATCH AI ==========")
print("       DATA EXPLORATION")
print("===================================\n")

# 1. Inspect dataset folders
print("1. DATASET FOLDER STRUCTURE\n")

for folder in base.iterdir():
    print(folder.name)

    if folder.is_dir():
        for item in list(folder.iterdir())[:10]:
            print("   ", item.name)

# 2. Inspect CSV files
print("\n2. CSV FILE INFORMATION\n")

csv_files = list(base.rglob("*.csv"))

for file in csv_files:
    print("\nCSV:", file.relative_to(base))

    try:
        df = pd.read_csv(file)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        print("\nFirst 3 records:")
        print(df.head(3).to_string(index=False))

    except Exception as e:
        print("Could not read:", e)

# 3. Count satellite images
print("\n3. IMAGE FILE INFORMATION\n")

extensions = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

images = [
    file for file in base.rglob("*")
    if file.is_file() and file.suffix.lower() in extensions
]

print("Total image files:", len(images))

for image in images[:20]:
    print(image.relative_to(base))

print("\n========== EXPLORATION DONE ==========")
