
import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from training.dataset import OilSpillDataset
from models.unet import UNet


print("===================================")
print("       TERRAWATCH AI")
print("       CLEAN PREDICTION")
print("===================================")


# 1. Set device
device = torch.device("cpu")


# 2. Load test dataset
dataset = OilSpillDataset("test")


# 3. Load trained U-Net model
model = UNet().to(device)

model.load_state_dict(
    torch.load(
        "checkpoints/best_unet.pth",
        map_location=device
    )
)

model.eval()


# 4. Select first test image
image, actual_mask = dataset[0]

input_image = image.unsqueeze(0).to(device)


# 5. Generate prediction
with torch.no_grad():

    output = model(input_image)

    probability = torch.sigmoid(output)

    probability = probability.squeeze().cpu().numpy()


# 6. Apply threshold
predicted_mask = (probability >= 0.5).astype(np.uint8)


# 7. Apply morphological closing
kernel = np.ones((3, 3), np.uint8)

cleaned_mask = cv2.morphologyEx(
    predicted_mask,
    cv2.MORPH_CLOSE,
    kernel
)


# 8. Find connected regions
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    cleaned_mask,
    connectivity=8
)


# 9. Remove extremely tiny regions
final_mask = np.zeros_like(cleaned_mask)

MIN_AREA = 3

for i in range(1, num_labels):

    area = stats[i, cv2.CC_STAT_AREA]

    if area >= MIN_AREA:

        final_mask[labels == i] = 1


# 10. Convert tensors into NumPy arrays
original = image.permute(1, 2, 0).numpy()

actual = actual_mask.squeeze(0).numpy()


# 11. Create red overlay
overlay = original.copy()

overlay[final_mask == 1] = (1.0, 0.0, 0.0)


# 12. Display all results
plt.figure(figsize=(15, 10))


plt.subplot(2, 3, 1)
plt.imshow(original)
plt.title("Original Satellite Image")
plt.axis("off")


plt.subplot(2, 3, 2)
plt.imshow(actual, cmap="gray")
plt.title("Actual Ground Truth")
plt.axis("off")


plt.subplot(2, 3, 3)
plt.imshow(probability, cmap="viridis", vmin=0, vmax=1)
plt.title("Prediction Probability")
plt.axis("off")


plt.subplot(2, 3, 4)
plt.imshow(predicted_mask, cmap="gray")
plt.title("Original U-Net Prediction")
plt.axis("off")


plt.subplot(2, 3, 5)
plt.imshow(final_mask, cmap="gray")
plt.title("Cleaned Prediction")
plt.axis("off")


plt.subplot(2, 3, 6)
plt.imshow(overlay)
plt.title("Final Spill Detection")
plt.axis("off")


plt.tight_layout()


# 13. Save result
os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/clean_prediction_result.png",
    dpi=150
)

plt.show()


# 14. Print prediction information
print("\n===================================")
print("       PREDICTION RESULTS")
print("===================================")

print("Original predicted pixels:", np.sum(predicted_mask))

print("Cleaned predicted pixels:", np.sum(final_mask))

print("Detected regions:", num_labels - 1)

print("\nPrediction completed!")

print("Saved: results/clean_prediction_result.png")
