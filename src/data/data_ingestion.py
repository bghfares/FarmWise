# data/data_ingestion.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_synthetic_data(num_days=30, freq='h'):
    """
    Génère des données synthétiques pour des capteurs d'irrigation et des données météo.
    """
    # Créer une plage horaire
    start_date = datetime.now() - timedelta(days=num_days)
    date_range = pd.date_range(start=start_date, periods=num_days * 24, freq=freq)
    
    # Données des capteurs
    data = pd.DataFrame({
        'timestamp': date_range,
        'soil_moisture': np.clip(np.random.normal(loc=30, scale=10, size=len(date_range)), 0, 100),
        'soil_temperature': np.random.normal(loc=20, scale=5, size=len(date_range)),
        'soil_pH': np.random.normal(loc=6.5, scale=0.5, size=len(date_range))
    })
    
    # Données météo
    data['rainfall'] = np.clip(np.random.exponential(scale=1, size=len(date_range)), 0, 20)
    data['ambient_temperature'] = np.random.normal(loc=25, scale=7, size=len(date_range))
    data['ambient_humidity'] = np.clip(np.random.normal(loc=60, scale=15, size=len(date_range)), 0, 100)
    
    return data

def save_data(data, filepath='c:/Users/azizm/OneDrive - ESPRIT/Bureau/Irrigation/smart_irrigation/data/raw/irrigation_data.csv'):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data.to_csv(filepath, index=False)
    print(f'Données sauvegardées dans {filepath}')

if __name__ == '__main__':
    data = generate_synthetic_data()
    save_data(data)
