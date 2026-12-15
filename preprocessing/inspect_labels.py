
from pathlib import Path
import pandas as pd

base = Path("data/raw/oilspill-detection-dataset")

print("\n========== TERRAWATCH AI ==========")
print("       LABEL INSPECTION")
print("===================================\n")

# STEP 1: Inspect important folders

for folder_name in ["IMAGES", "RASTER", "CSV", "splits"]:
    folder = base / folder_name

    print(f"\n--- {folder_name} ---")

    if folder.exists():
        for item in list(folder.iterdir())[:15]:
            print(item.name)
    else:
        print("Folder not found at this location.")

# STEP 2: Inspect train, validation and test CSV files

print("\n========== CSV INFORMATION ==========")

for name in ["train.csv", "val.csv", "test.csv"]:

    matches = list(base.rglob(name))

    for file in matches:
        print("\nFile:", file.relative_to(base))

        try:
            df = pd.read_csv(file)

            print("Number of rows:", len(df))
            print("Column names:", list(df.columns))

            print("\nFirst 5 records:")
            print(df.head().to_string(index=False))

        except Exception as error:
            print("Reading error:", error)

# STEP 3: Find possible mask files

print("\n========== RASTER FILES ==========")

raster_extensions = [".tif", ".tiff", ".png"]

raster_files = [
    f for f in (base / "RASTER").rglob("*")
    if f.is_file()
    and f.suffix.lower() in raster_extensions
] if (base / "RASTER").exists() else []

print("Raster files found:", len(raster_files))

for file in raster_files[:20]:
    print(file.relative_to(base))

print("\n========== INSPECTION FINISHED ==========")
