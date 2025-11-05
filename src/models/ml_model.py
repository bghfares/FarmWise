# models/ml_model.py

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
from src.data.data_preprocessing import load_data, preprocess_data




def create_target(df, threshold=0.3):
    # Cible binaire : 1 si Soil Moisture inférieur au seuil, sinon 0
    df['need_irrigation'] = (df['Soil Moisture'] < threshold).astype(int)

    return df

def train_ml_model():
    df = load_data()
    df, scaler = preprocess_data(df)
    df = create_target(df)
    
    # Sélection des features
    features = ['Soil Moisture', 'Temperature', 'Soil Humidity']

    X = df[features]
    y = df['need_irrigation']
    
    # Division en train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Entraînement du modèle
    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)

    clf.fit(X_train, y_train)
    
    # Évaluation rapide
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Accuracy du modèle ML: {accuracy:.2f}')
    
    # Sauvegarde du modèle
    with open('models/ml_model.pkl', 'wb') as f:
        pickle.dump(clf, f)
    print("Modèle ML entraîné et sauvegardé.")

if __name__ == '__main__':
    train_ml_model()
