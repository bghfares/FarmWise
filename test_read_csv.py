import pandas as pd

try:
    crop = pd.read_csv("data/raw/Crop_recommendation.csv")
    print("CSV file read successfully!")
    print(crop.head())
except FileNotFoundError as e:
    print(f"Error: {e}")
