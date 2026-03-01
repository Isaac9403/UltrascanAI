

#### **PyTorch** (Primary Framework)

import torch
import torch.nn as nn
from monai.networks.nets import UNet

# Example: U-Net for fetal plane detection
model = UNet(
    spatial_dims=2,
    in_channels=1,  # Grayscale ultrasound
    out_channels=7,  # 7 fetal planes
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
)



#### **TensorFlow/Keras** (Alternative)
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model  # needed for functional API

# Transfer learning for gestational age estimation
base_model = ResNet50(weights='imagenet', include_top=False)
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1, activation='linear')(x)  # GA in days
# use Model instead of reusing the PyTorch `model` variable
model = Model(inputs=base_model.input, outputs=x)




### 4.3 SPECIFIC AI ARCHITECTURES FOR ULTRASOUND

#### **A. Standard Plane Detection**

from monai.networks.nets import ResNet
from monai.networks.blocks import SEBlock  # Attention mechanism

model = ResNet(
    block='bottleneck',
    layers=[3, 4, 6, 3],  # ResNet-50 architecture
    block_inplanes=[64, 128, 256, 512],  # required for ResNet constructor
    spatial_dims=2,
    n_input_channels=1,
    num_classes=7  # 7 standard planes
)



#### **B. Segmentation (for Measurements)**

from monai.networks.nets import UNet

model = UNet(
    spatial_dims=2,
    in_channels=1,
    out_channels=3,  # Background, fetal head, skull
    channels=(64, 128, 256, 512, 1024),
    strides=(2, 2, 2, 2),
)

from monai.losses import DiceLoss, FocalLoss

# combine losses properly; FocalLoss doesn't support scalar multiplication directly
dice = DiceLoss(to_onehot_y=True, softmax=True)
focal = FocalLoss()

def loss_fn(pred, target):
    # weight focal loss by 0.5
    return dice(pred, target) + 0.5 * focal(pred, target)

loss = loss_fn  # use this callable during training


#### **C. Gestational Age Estimation**
from monai.networks.nets import EfficientNetBN

model = EfficientNetBN(
    model_name='efficientnet-b4',
    spatial_dims=2,
    in_channels=1,
    num_classes=1  # Regression for GA in days
)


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
