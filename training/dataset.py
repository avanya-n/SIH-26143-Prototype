
import os
import cv2
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


class OilSpillDataset(Dataset):

    def __init__(self, split, image_size=256):

        self.image_dir = os.path.join(
            "data", "processed", split, "images"
        )

        self.mask_dir = os.path.join(
            "data", "processed", split, "masks"
        )

        self.image_size = image_size

        self.image_files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(".png")
        ])

        self.mask_files = sorted([
            f for f in os.listdir(self.mask_dir)
            if f.lower().endswith(".png")
        ])

        if set(self.image_files) != set(self.mask_files):
            raise ValueError(
                f"Image-mask filenames do not match in {split}"
            )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):

        filename = self.image_files[index]

        image_path = os.path.join(
            self.image_dir, filename
        )

        mask_path = os.path.join(
            self.mask_dir, filename
        )

        # Read satellite image
        image = cv2.imread(image_path)

        # Read binary mask
        mask = cv2.imread(
            mask_path, cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise ValueError(
                f"Could not read image or mask: {filename}"
            )

        # Convert BGR to RGB
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        # Resize image and mask
        image = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST
        )

        # Normalize image between 0 and 1
        image = image.astype(np.float32) / 255.0

        # Ensure binary mask values are 0 or 1
        mask = (mask > 0).astype(np.float32)

        # Convert image to PyTorch format: C, H, W
        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        )

        # Convert mask to PyTorch format: 1, H, W
        mask = torch.from_numpy(
            mask[np.newaxis, :, :]
        )

        return image, mask


# Test the dataset loader
if __name__ == "__main__":

    print("===================================")
    print("       TERRAWATCH AI")
    print("       DATA LOADER TEST")
    print("===================================")

    train_dataset = OilSpillDataset("train")
    val_dataset = OilSpillDataset("val")
    test_dataset = OilSpillDataset("test")

    print("\nDataset sizes:")
    print("Training:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Testing:", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )

    images, masks = next(iter(train_loader))

    print("\nBatch verification:")
    print("Image batch shape:", images.shape)
    print("Mask batch shape:", masks.shape)

    print("Image minimum:", images.min().item())
    print("Image maximum:", images.max().item())

    print("Mask unique values:", torch.unique(masks))

    print("\nDATA LOADER TEST COMPLETED")
