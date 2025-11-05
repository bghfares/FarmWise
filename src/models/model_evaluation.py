import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_lstm_model(test_data, sequence_length=24, prediction_steps=1):
    """
    Evaluates LSTM model performance with enhanced metrics and visualization
    Args:
        test_data: DataFrame containing test data
        sequence_length: Number of timesteps in each sequence
        prediction_steps: Steps ahead to predict
    Returns:
        Dictionary containing evaluation metrics and results
    """
    try:
        # Load model and scaler
        model = load_model('models/lstm_model.h5')
        with open('models/lstm_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Preprocess test data
        try:
            from src.data.data_preprocessing import preprocess_data, create_sequences
        except ImportError:
            from .data.data_preprocessing import preprocess_data, create_sequences

        test_processed, _ = preprocess_data(test_data, sequence_length)
        test_sequences = create_sequences(test_processed, sequence_length, prediction_steps)
        
        if not test_sequences:
            raise ValueError("No test sequences created")
            
        X_test, y_test = prepare_lstm_data(test_sequences)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        
        # Save metrics
        pd.DataFrame(metrics, index=[0]).to_csv('models/lstm_evaluation_metrics.csv', index=False)
        
        # Plot results
        plt.figure(figsize=(12, 6))
        plt.plot(y_test, label='Actual', alpha=0.7)
        plt.plot(y_pred, label='Predicted', alpha=0.7)
        plt.title('LSTM Model Predictions vs Actual')
        plt.xlabel('Time Steps')
        plt.ylabel('Scaled Soil Moisture')
        plt.legend()
        plt.grid(True)
        plt.savefig('models/lstm_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\nEvaluation Results:")
        print(f"MSE: {metrics['mse']:.4f}")
        print(f"MAE: {metrics['mae']:.4f}") 
        print(f"R2 Score: {metrics['r2']:.4f}")
        
        return {
            'metrics': metrics,
            'y_test': y_test,
            'y_pred': y_pred
        }
        
    except Exception as e:
        print(f"Evaluation error: {str(e)}")
        raise

def prepare_lstm_data(sequences):
    """Prepares evaluation data from sequences"""
    if not sequences:
        return np.array([]), np.array([])
        
    X = np.array([seq[0] for seq in sequences])
    y = np.array([seq[1] for seq in sequences])
    return X, y

if __name__ == '__main__':
    try:
        from src.data.data_preprocessing import load_data
    except ImportError:
        from .data.data_preprocessing import load_data

    # Use irrig.csv as specified
    test_df = load_data('data/raw/irrig.csv')

    if test_df is not None:
        evaluate_lstm_model(test_df)
