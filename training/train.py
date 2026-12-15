
import os
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from training.dataset import OilSpillDataset
from models.unet import UNet


# Device configuration
device = torch.device("cpu")

print("===================================")
print("       TERRAWATCH AI")
print("       IMPROVED MODEL TRAINING")
print("===================================")


# Reproducibility
torch.manual_seed(42)


# Training settings
EPOCHS = 40
BATCH_SIZE = 2
LEARNING_RATE = 0.0005

os.makedirs("checkpoints", exist_ok=True)


# Load datasets
train_dataset = OilSpillDataset("train")
val_dataset = OilSpillDataset("val")


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Data augmentation
def augment_batch(images, masks):

    augmented_images = []
    augmented_masks = []

    for i in range(images.size(0)):

        image = images[i]
        mask = masks[i]

        # Random horizontal flip
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])

        # Random vertical flip
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[1])

        # Random rotation by 90, 180 or 270 degrees
        rotations = torch.randint(0, 4, (1,)).item()

        image = torch.rot90(image, rotations, dims=[1, 2])
        mask = torch.rot90(mask, rotations, dims=[1, 2])

        augmented_images.append(image)
        augmented_masks.append(mask)

    return (
        torch.stack(augmented_images),
        torch.stack(augmented_masks)
    )


# Create model
model = UNet().to(device)


# Loss functions
bce_loss = nn.BCEWithLogitsLoss()


def dice_loss(predictions, targets):

    predictions = torch.sigmoid(predictions)

    smooth = 1.0

    intersection = (predictions * targets).sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        predictions.sum() + targets.sum() + smooth
    )

    return 1.0 - dice


def combined_loss(predictions, targets):

    return (
        bce_loss(predictions, targets)
        + dice_loss(predictions, targets)
    )


# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5
)


# Validation function
def validate():

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            loss = combined_loss(outputs, masks)

            total_loss += loss.item()

    return total_loss / len(val_loader)


# Training loop
best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    for images, masks in train_loader:

        images = images.to(device)
        masks = masks.to(device)

        # Apply augmentation only to training data
        images, masks = augment_batch(images, masks)

        optimizer.zero_grad()

        outputs = model(images)

        loss = combined_loss(outputs, masks)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    val_loss = validate()

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {avg_train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"LR: {current_lr:.6f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "checkpoints/best_unet.pth"
        )

        print("Best model saved!")


print("\n===================================")
print("IMPROVED MODEL TRAINING COMPLETED")
print("Best validation loss:", best_val_loss)
print("===================================")
