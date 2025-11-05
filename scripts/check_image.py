from PIL import Image

image_path = 'data/NDVI_SidiBouzid_2023.tif'

try:
    with Image.open(image_path) as img:
        img.show()
        print("Image loaded successfully.")
except Exception as e:
    print(f"Error loading image: {e}")
