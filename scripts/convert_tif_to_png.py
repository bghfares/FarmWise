from PIL import Image
import numpy as np
import rasterio

# Chemin du fichier source et du fichier de sortie
source_path = "c:/Users/azizm/OneDrive - ESPRIT/Bureau/agrisense/data/NDVI_SidiBouzid_2023.tif"
output_path = "c:/Users/azizm/OneDrive - ESPRIT/Bureau/agrisense/src/visualization/static/images/ndvi_anomalies_map.png"

# Conversion du fichier TIF en PNG avec normalisation
try:
    with rasterio.open(source_path) as src:
        ndvi_data = src.read(1)  # Lire la première bande

        # Normaliser les valeurs NDVI entre 0 et 255
        ndvi_normalized = ((ndvi_data - np.min(ndvi_data)) / (np.max(ndvi_data) - np.min(ndvi_data)) * 255).astype(np.uint8)

        # Convertir en image et sauvegarder
        img = Image.fromarray(ndvi_normalized)
        img.save(output_path, "PNG")
        print(f"Image convertie avec succès : {output_path}")
except Exception as e:
    print(f"Erreur lors de la conversion : {e}")