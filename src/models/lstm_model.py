# models/lstm_model.py

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import pickle
from ..data.data_preprocessing import load_data, preprocess_data, create_sequences







def prepare_lstm_data(sequences):
    """
    Prepares X (features) and y (target) from preprocessed sequences.
    Sequences should be tuples of (features, target) from create_sequences().
    """
    if not sequences:
        return np.array([]), np.array([])
        
    X = np.array([seq[0] for seq in sequences])  # Features
    y = np.array([seq[1] for seq in sequences])  # Targets
    
    return X, y


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(128, activation='tanh', return_sequences=True, 
             input_shape=input_shape, dropout=0.2),
        LSTM(64, activation='tanh', dropout=0.2),
        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    return model


def train_lstm_model(sequence_length=24, prediction_steps=1):
    try:
        # Load and prepare data
        df = load_data()
        if df is None:
            raise ValueError("Failed to load data")
            
        df_processed, scaler = preprocess_data(df, sequence_length)
        sequences = create_sequences(df_processed, 
                                  sequence_length, 
                                  prediction_steps)

        if not sequences:
            raise ValueError("No sequences created from data")
            
        X, y = prepare_lstm_data(sequences)
        
        # Adjust input dimension
        input_shape = (X.shape[1], X.shape[2])
        model = build_lstm_model(input_shape)
        
        # Print model summary
        print("\nModel Architecture:")
        model.summary()
        
        # Train with validation split
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        print("\nTraining model...")
        history = model.fit(
            X, y,
            epochs=50,
            batch_size=32,
            validation_split=0.2,
            callbacks=[es],
            verbose=1
        )
        
        # Save artifacts
        model.save('models/lstm_model.h5')
        with open('models/lstm_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        with open('models/training_history.pkl', 'wb') as f:
            pickle.dump(history.history, f)
            
        print("\nTraining completed successfully")
        print(f"Model saved to models/lstm_model.h5")
        print(f"Final loss: {history.history['loss'][-1]:.4f}")
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        raise



if __name__ == '__main__':
    train_lstm_model()
