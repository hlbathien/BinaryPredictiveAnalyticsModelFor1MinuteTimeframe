import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import joblib
import os
import time
import argparse
import sys

def load_trained_model(model_path="../models/lstm_model.keras", scaler_path="../models/scaler.joblib"):
    """
    Load the trained model and scaler
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model
    scaler_path : str
        Path to the saved scaler
        
    Returns:
    --------
    tuple
        (model, scaler)
    """
    print(f"Loading model from {model_path}...")
    
    try:
        model = load_model(model_path)
        print("Model loaded successfully")
        
        # Check if scaler exists and load it
        if os.path.exists(scaler_path):
            print(f"Loading scaler from {scaler_path}...")
            scaler = joblib.load(scaler_path)
            print("Scaler loaded successfully")
        else:
            print(f"Scaler not found at {scaler_path}, will create a new one")
            scaler = StandardScaler()
            
        return model, scaler
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

def parse_ohlc_data(data_string):
    """
    Parse OHLC data from a string
    
    Parameters:
    -----------
    data_string : str
        String containing OHLC data
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with parsed OHLC data
    """
    lines = data_string.strip().split('\n')
    data = []
    
    for line in lines:
        parts = line.split(',')
        if len(parts) >= 7:  # Make sure we have all the fields
            timestamp = parts[0]
            open_price = float(parts[1])
            high_price = float(parts[2])
            low_price = float(parts[3])
            close_price = float(parts[4])
            volume = float(parts[5])
            target = int(parts[6])
            
            data.append([timestamp, open_price, high_price, low_price, close_price, volume, target])
    
    df = pd.DataFrame(data, columns=['DateTime', 'Open', 'High', 'Low', 'Close', 'Volume', 'Target'])
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df.set_index('DateTime', inplace=True)
    
    return df

def calculate_technical_indicators(df):
    """
    Calculate technical indicators for the model
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with OHLC data
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with added technical indicators
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Calculate EMA 20
    df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    
    # Calculate RSI 14
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['rsi_14'] = 100 - (100 / (1 + rs))
    
    # Calculate Bollinger Bands (20, 2)
    sma_20 = df['Close'].rolling(window=20).mean()
    std_20 = df['Close'].rolling(window=20).std()
    df['bb_high'] = sma_20 + (std_20 * 2)
    df['bb_low'] = sma_20 - (std_20 * 2)
    
    # Calculate return
    df['return'] = df['Close'].pct_change()
    
    # Fill NaN values
    df.fillna(method='bfill', inplace=True)
    df.fillna(method='ffill', inplace=True)
    
    # If still have NaN values, fill with zeros
    df.fillna(0, inplace=True)
    
    return df

def prepare_sequence(df, scaler, seq_length=16):
    """
    Prepare sequence data for the model
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with OHLC data and technical indicators
    scaler : sklearn.preprocessing.StandardScaler
        Scaler for feature normalization
    seq_length : int
        Length of sequences for model input
        
    Returns:
    --------
    numpy.ndarray
        Prepared sequence data
    """
    # Define features to use
    price_features = ['Open', 'High', 'Low', 'Close']
    technical_features = ['ema_20', 'rsi_14', 'bb_high', 'bb_low', 'return']
    features = price_features + technical_features
    
    # Check if we have enough data
    if len(df) < seq_length:
        raise ValueError(f"Not enough data points. Need at least {seq_length}, but got {len(df)}")
    
    # Extract features
    feature_data = df[features].values
    
    # Scale features
    scaled_data = scaler.fit_transform(feature_data)
    
    # Create sequence
    X = np.zeros((1, seq_length, len(features)))
    X[0] = scaled_data[-seq_length:]
    
    return X

def get_prediction(model, X):
    """
    Get prediction from the model
    
    Parameters:
    -----------
    model : tensorflow.keras.Model
        Trained model
    X : numpy.ndarray
        Input sequence data
        
    Returns:
    --------
    dict
        Prediction results
    """
    # Get model prediction
    start_time = time.time()
    prediction_prob = model.predict(X, verbose=0)[0][0]
    end_time = time.time()
    
    # Convert to binary prediction (0 or 1)
    prediction = 1 if prediction_prob > 0.5 else 0
    
    # Create result dictionary
    result = {
        'prediction': prediction,
        'probability': float(prediction_prob),
        'signal': 'BUY' if prediction == 1 else 'SELL',
        'confidence': float(max(prediction_prob, 1 - prediction_prob)),
        'prediction_time_ms': (end_time - start_time) * 1000
    }
    
    return result

def predict_next_bar(data_string, model_path="../models/lstm_model.keras", scaler_path="../models/scaler.joblib"):
    """
    Generate prediction for the next bar
    
    Parameters:
    -----------
    data_string : str
        String containing OHLC data
    model_path : str
        Path to the saved model
    scaler_path : str
        Path to the saved scaler
        
    Returns:
    --------
    dict
        Prediction result
    """
    # Load model and scaler
    model, scaler = load_trained_model(model_path, scaler_path)
    
    # Parse input data
    df = parse_ohlc_data(data_string)
    
    # Calculate technical indicators
    df_with_indicators = calculate_technical_indicators(df)
    
    # Prepare sequence for model
    X = prepare_sequence(df_with_indicators, scaler)
    
    # Get prediction
    result = get_prediction(model, X)
    
    # Add timestamp of prediction
    result['timestamp'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    
    return result

def save_scaler(scaler, path="../models/scaler.joblib"):
    """
    Save the scaler to disk
    
    Parameters:
    -----------
    scaler : sklearn.preprocessing.StandardScaler
        Scaler to save
    path : str
        Path to save the scaler
    """
    directory = os.path.dirname(path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    
    joblib.dump(scaler, path)
    print(f"Scaler saved to {path}")

def main():
    """
    Main function for CLI usage
    """
    parser = argparse.ArgumentParser(description='Predict next bar direction using trained model')
    parser.add_argument('--input', '-i', type=str, help='Input file with OHLC data')
    parser.add_argument('--model', '-m', type=str, default="../models/lstm_model.keras", 
                        help='Path to trained model')
    parser.add_argument('--scaler', '-s', type=str, default="../models/scaler.joblib", 
                        help='Path to fitted scaler')
    
    args = parser.parse_args()
    
    # If input file is provided, read from it
    if args.input:
        with open(args.input, 'r') as f:
            data_string = f.read()
    else:
        # Otherwise, read from stdin
        print("Enter OHLC data (press Ctrl+D or Ctrl+Z when finished):")
        data_string = sys.stdin.read()
    
    # Generate prediction
    result = predict_next_bar(data_string, args.model, args.scaler)
    
    # Print result
    print("\nPrediction Result:")
    print(f"Signal: {result['signal']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Timestamp: {result['timestamp']}")
    
    return result

if __name__ == "__main__":
    main()
