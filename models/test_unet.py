
import torch
from unet import UNet

print("===================================")
print("       TERRAWATCH AI")
print("       U-NET MODEL TEST")
print("===================================")

model = UNet()

# Create a sample satellite image
sample = torch.randn(1, 3, 256, 256)

# Test model
with torch.no_grad():
    prediction = model(sample)

print("Input shape:", sample.shape)
print("Output shape:", prediction.shape)

print("\nU-Net model created successfully!")
