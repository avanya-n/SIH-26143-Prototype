
import torch
import numpy as np

from torch.utils.data import DataLoader
from training.dataset import OilSpillDataset
from models.unet import UNet


device = torch.device("cpu")

print("===================================")
print("       TERRAWATCH AI")
print("       MODEL COMPARISON")
print("===================================")


# Load validation dataset
dataset = OilSpillDataset("val")

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)


# Load both models
model_paths = {
    "OLD MODEL": "checkpoints/best_unet_old.pth",
    "NEW MODEL": "checkpoints/best_unet.pth"
}

thresholds = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

def evaluate_model(model_path, model_name):

    model = UNet().to(device)

    model.load_state_dict(
        torch.load(model_path, map_location=device)
    )

    model.eval()

    results = {}

    for threshold in thresholds:

        TP = 0
        FP = 0
        FN = 0
        TN = 0

        with torch.no_grad():

            for images, masks in loader:

                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)

                probabilities = torch.sigmoid(outputs)

                predictions = (probabilities >= threshold).float()

                TP += ((predictions == 1) & (masks == 1)).sum().item()
                FP += ((predictions == 1) & (masks == 0)).sum().item()
                FN += ((predictions == 0) & (masks == 1)).sum().item()
                TN += ((predictions == 0) & (masks == 0)).sum().item()

        dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)

        iou = TP / (TP + FP + FN + 1e-8)

        precision = TP / (TP + FP + 1e-8)

        recall = TP / (TP + FN + 1e-8)

        results[threshold] = dice

        print(f"\n{model_name} | Threshold: {threshold}")
        print(f"Dice:      {dice:.4f}")
        print(f"IoU:       {iou:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")

    best_threshold = max(results, key=results.get)

    print("\nBest validation threshold:", best_threshold)
    print("Best validation Dice:", round(results[best_threshold], 4))

    return results


all_results = {}

for name, path in model_paths.items():

    print("\n-----------------------------------")
    print("Evaluating:", name)
    print("-----------------------------------")

    all_results[name] = evaluate_model(path, name)


print("\n===================================")
print("       COMPARISON SUMMARY")
print("===================================")

for name, results in all_results.items():

    best_threshold = max(results, key=results.get)

    print(
        name,
        "| Best threshold:",
        best_threshold,
        "| Best Dice:",
        round(results[best_threshold], 4)
    )

print("\nMODEL COMPARISON COMPLETED")
