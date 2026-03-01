### 4.4 DATA PREPROCESSING PIPELINE

from monai.transforms import (
    Compose, LoadImage, EnsureChannelFirst,
    ScaleIntensity, RandRotate, RandZoom,
    RandGaussianNoise, Resize, ToTensor
)

# Training transforms
train_transforms = Compose([
    LoadImage(image_only=True),
    EnsureChannelFirst(),
    ScaleIntensity(),  # Normalize pixel values
    Resize((224, 224)),  # Standard input size
    RandRotate(range_x=0.2, prob=0.5),
    RandZoom(min_zoom=0.9, max_zoom=1.1, prob=0.5),
    RandGaussianNoise(std=0.01, prob=0.3),
    ToTensor()
])

# Inference transforms (no augmentation)
val_transforms = Compose([
    LoadImage(image_only=True),
    EnsureChannelFirst(),
    ScaleIntensity(),
    Resize((224, 224)),
    ToTensor()
])
