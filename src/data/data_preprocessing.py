import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def load_data(filepath='data/raw/irrigation_data.csv'):
    print("Loading data from:", filepath)
    print("Data loaded successfully.")
    print("Data loading completed.")
>>>>>>> e2355bc37ae82318c302be18270b935a8e196a0e
=======
def load_data(filepath='data/raw/irrig.csv'):
    try:
        df = pd.read_csv(filepath)
        print("Loading data from:", filepath)
        print(f"Data loaded successfully. Number of records: {len(df)}")
=======
def load_data(filepath='data/raw/irrigation_data.csv'):
    print("Loading data from:", filepath)
    print("Data loaded successfully.")
    print("Data loading completed.")
>>>>>>> e2355bc37ae82318c302be18270b935a8e196a0e

        # Remove leading/trailing whitespaces from column names
        df.columns = df.columns.str.strip()

    except Exception as e:
        print(f"Error loading data: {e}")
        return None
    return df

def preprocess_data(df, sequence_length=24):
    """Enhanced preprocessing with time-aware feature engineering"""
    print("Preprocessing data...")

    # Handle missing values
    df = advanced_missing_data_handling(df)

    # Handle outliers for all relevant features
    features = ['Soil Moisture', 'Temperature', 'Soil Humidity']
    for col in features:
        if col not in df.columns:
            raise ValueError(f"'{col}' column is missing in the dataset.")
        
        # Remove outliers using IQR
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= (Q1 - 1.5*IQR)) & (df[col] <= (Q3 + 1.5*IQR))]

    # Feature scaling
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])

    # Time-based features
    if hasattr(df.index, 'hour'):
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        features.extend(['hour', 'day_of_week'])
    
    # Add rolling statistics
    for col in ['Soil Moisture', 'Temperature']:
        df[f'{col}_rolling_mean'] = df[col].rolling(window=sequence_length).mean()
        df[f'{col}_rolling_std'] = df[col].rolling(window=sequence_length).std()
        features.extend([f'{col}_rolling_mean', f'{col}_rolling_std'])
    
    # Final cleaning after feature engineering
    df.dropna(inplace=True)
    
    return df, scaler

def visualize_missing_data(df):
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    plt.title('Missing Data Visualization')
    plt.show()

def create_sequences(df, sequence_length=24, prediction_steps=1):
    """Create sequences using all relevant features with configurable prediction horizon"""
    if df.empty:
        print("DataFrame is empty. No sequences can be created.")
        return []

    features = ['Soil Moisture', 'Temperature', 'Soil Humidity']
    sequences = []
    
    for i in range(len(df) - sequence_length - prediction_steps):
        # Get sequence of features
        seq_features = df.iloc[i:i+sequence_length][features].values
        # Get target value (soil moisture 'prediction_steps' ahead)
        target = df.iloc[i+sequence_length+prediction_steps-1]['Soil Moisture']
        sequences.append((seq_features, target))
        
    print(f"Created {len(sequences)} sequences with {len(features)} features")
    return sequences

def advanced_missing_data_handling(df):
    """Advanced imputation for specific columns"""
    for column in df.columns:
        if df[column].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column].interpolate(method='linear', inplace=True)
            else:
                df[column].fillna(df[column].mode()[0], inplace=True)
    return df

if __name__ == '__main__':
    df = load_data()
    if df is not None:
        df = advanced_missing_data_handling(df)
        df_processed, scaler = preprocess_data(df)
        visualize_missing_data(df_processed)
        sequences = create_sequences(df_processed)
        print(f'Number of sequences created: {len(sequences)}')
        print("Data preprocessing completed.")
