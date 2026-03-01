### 4.6 MOBILE AI DEPLOYMENT

#### **PyTorch Mobile**

# Export trained model for mobile
from logging import critical
import os
import torch

# Load your trained model
model_path = 'plane_detector.pth'
if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model file '{model_path}' not found. "
        "Please train and save the model first using training.py or baseline.py"
    )

model = torch.load(model_path)
model.eval()

# Convert to TorchScript
scripted_model = torch.jit.script(model)
scripted_model.save('plane_detector_mobile.pth')


#### **TensorFlow Lite**
import tensorflow as tf

# Convert Keras model
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

