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
    return dice(pred, target) + 0.5 * focal(pred, target)

loss = loss_fn


#### **C. Gestational Age Estimation**

from monai.networks.nets import EfficientNetBN

model = EfficientNetBN(
    model_name='efficientnet-b4',
    spatial_dims=2,
    in_channels=1,
    num_classes=1  # Regression for GA in days
)
