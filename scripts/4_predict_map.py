import torch
import cv2
import numpy as np
from scripts.model_train_3 import CropHealthCNN  # Import the model class
from scripts.preprocess_2 import create_patches, load_image  # Import the functions

# Charger le modèle
# Recreate the model architecture to match the keys in state_dict
from torch import nn
model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(32 * 16 * 16, 128),
    nn.ReLU(),
    nn.Linear(128, 2)
)
model.load_state_dict(torch.load('models/cnn_crop_health.pth'))  # Load the state dictionary
model.eval()

# Charger l'image NDVI
image_path = 'data/NDVI_SidiBouzid_2023.tif'
try:
    image = load_image(image_path)  # Use the load_image function to load the image
except ValueError as e:
    print(e)
    exit(1)  # Exit the script if the image cannot be loaded

# Découper l'image en patchs
patches = create_patches(image)

# Prédire les labels pour chaque patch
predictions = []
for patch in patches:
    patch = torch.tensor(patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    output = model(patch)
    _, pred = torch.max(output, 1)
    predictions.append(pred.item())

# Reconstituer la carte à partir des prédictions
height, width = image.shape
pred_map = np.zeros((height, width))
num_patches = len(patches)  # Get the number of patches
idx = 0
for i in range(0, height, 64):
    for j in range(0, width, 64):
        if idx < num_patches:  # Check if idx is within the range of predictions
            pred_map[i:i+64, j:j+64] = predictions[idx]
            idx += 1
        else:
            break  # Exit the loop if there are no more predictions

# Debugging output to check the shape of pred_map
print(f"Shape of prediction map: {pred_map.shape}")

# Sauvegarder l'image de prédiction
output_path = 'outputs/health_map.png'
if cv2.imwrite(output_path, pred_map * 255):
    print(f"Prediction map saved successfully at {output_path}.")
else:
    print(f"Failed to save prediction map at {output_path}.")
