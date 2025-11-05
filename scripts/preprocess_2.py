import numpy as np
import cv2
import os
import glob

# Charger une image NDVI
def load_image(image_path):
    from PIL import Image
    image = Image.open(image_path).convert('L')  # Convert to grayscale
    image = np.array(image)  # Convert to NumPy array
    if image is None:
        raise ValueError(f"Image at path '{image_path}' could not be loaded. Please check the file path and format.")
    return image

# Découpe l'image en patchs
def create_patches(image, patch_size=64, stride=None):
    """
    Découpe une image en patchs de taille spécifiée.

    Args:
        image (np.ndarray): Image d'entrée sous forme de tableau NumPy.
        patch_size (int): Taille des patchs (par défaut 64x64).
        stride (int, optional): Pas de découpe. Si None, utilise patch_size.

    Returns:
        np.ndarray: Tableau contenant les patchs découpés.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError("L'entrée doit être un tableau NumPy.")

    if len(image.shape) != 2:
        raise ValueError("L'image doit être en niveaux de gris (2 dimensions).")

    if stride is None:
        stride = patch_size

    patches = []
    h, w = image.shape
    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            patch = image[i:i+patch_size, j:j+patch_size]
            patches.append(patch)

    return np.array(patches)

# Exemple d'appel
image_path = 'data/NDVI_SidiBouzid_2023.tif'
image = load_image(image_path)
patches = create_patches(image)

# Sauvegarder les patches
np.save('data/patches.npy', patches)
