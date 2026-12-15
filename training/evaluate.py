
import torch

from torch.utils.data import DataLoader
from training.dataset import OilSpillDataset
from models.unet import UNet


print("===================================")
print("       TERRAWATCH AI")
print("       FINAL MODEL EVALUATION")
print("===================================")


# Device configuration
device = torch.device("cpu")


# Selected model configuration
MODEL_PATH = "checkpoints/best_unet_old.pth"
THRESHOLD = 0.75


# Load test dataset
test_dataset = OilSpillDataset("test")

test_loader = DataLoader(
    test_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)


# Load selected U-Net model
model = UNet().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()


# Confusion counts
TP = 0
FP = 0
FN = 0
TN = 0


# Evaluate model
with torch.no_grad():

    for images, masks in test_loader:

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = (
            probabilities >= THRESHOLD
        ).float()

        TP += ((predictions == 1) & (masks == 1)).sum().item()

        FP += ((predictions == 1) & (masks == 0)).sum().item()

        FN += ((predictions == 0) & (masks == 1)).sum().item()

        TN += ((predictions == 0) & (masks == 0)).sum().item()


# Calculate metrics
epsilon = 1e-7

dice = (2 * TP) / (2 * TP + FP + FN + epsilon)

iou = TP / (TP + FP + FN + epsilon)

precision = TP / (TP + FP + epsilon)

recall = TP / (TP + FN + epsilon)


# Display results
print("\nFINAL TEST DATASET RESULTS")

print("Model:", MODEL_PATH)

print("Threshold:", THRESHOLD)

print("Test images:", len(test_dataset))

print("Dice Score:", round(dice, 4))

print("IoU Score:", round(iou, 4))

print("Precision:", round(precision, 4))

print("Recall:", round(recall, 4))


print("\nConfusion counts:")

print("True Positives:", TP)

print("False Positives:", FP)

print("False Negatives:", FN)

print("True Negatives:", TN)


print("\n===================================")
print("FINAL MODEL EVALUATION COMPLETED")
print("===================================")
