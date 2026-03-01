# Standard plane detector

import torch
from monai.networks.nets import ResNet
from monai.data import DataLoader, Dataset
from monai.transforms import Compose, LoadImage, Resize, ToTensor, ScaleIntensity

# Set device (use GPU if available, else CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Define transforms
train_transforms = Compose([
    LoadImage(image_only=True),
    ScaleIntensity(),
    Resize((224, 224)),
    ToTensor()
])

# 1. Prepare data
# Create synthetic dummy data for demonstration (replace with real data in production)
import numpy as np

def create_dummy_batch(batch_size=4):
    """Generate dummy batch of images and labels"""
    images = torch.randn(batch_size, 1, 224, 224)  # (batch, channels, height, width)
    labels = torch.randint(0, 7, (batch_size,))     # labels 0-6 for 7 classes
    return images, labels

# Simulate DataLoader behavior with dummy data
class DummyDataLoader:
    def __init__(self, num_batches=8, batch_size=4):
        self.num_batches = num_batches
        self.batch_size = batch_size
    
    def __iter__(self):
        for _ in range(self.num_batches):
            images, labels = create_dummy_batch(self.batch_size)
            yield {'image': images, 'label': labels}
    
    def __len__(self):
        return self.num_batches

train_loader = DummyDataLoader(num_batches=8, batch_size=4)

# 2. Define model
model = ResNet(
    block='bottleneck',
    layers=[3, 4, 6, 3],
    block_inplanes=[64, 128, 256, 512],
    spatial_dims=2,
    n_input_channels=1,
    num_classes=7
).to(device)

# 3. Training loop
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_function = torch.nn.CrossEntropyLoss()

for epoch in range(5):  # 5 epochs for demo with dummy data
    model.train()
    epoch_loss = 0
    for batch_data in train_loader:
        inputs, labels = batch_data['image'].to(device), batch_data['label'].to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f'Epoch {epoch}, Loss: {epoch_loss/len(train_loader)}')

# 4. Save model
# for mobile conversion we save the whole model object rather than just its
# state_dict.  mobile.py expects to be able to call .eval() on the loaded
# object.
print(f'Model saved to plane_detector.pth')
torch.save(model, 'plane_detector.pth')