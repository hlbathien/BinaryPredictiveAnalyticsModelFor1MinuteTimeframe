import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import time
from tqdm import tqdm

def create_target(df):
    """Create binary target: 1 if next candle close > current close, 0 otherwise"""
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)  # Drop the last row since it has no target
    return df

def create_sequences_vectorized(df, features, target, seq_length=16):
    """Create sequences efficiently using vectorized operations"""
    # Convert features to numpy array for faster processing
    feature_data = df[features].values
    target_data = df[target].values
    
    # Total number of sequences
    n_sequences = len(df) - seq_length
    
    # Initialize arrays
    X = np.zeros((n_sequences, seq_length, len(features)))
    y = np.zeros(n_sequences)
    
    print(f"Creating {n_sequences} sequences...")
    start_time = time.time()
    
    # Efficient way to create sequences
    for i in range(seq_length):
        X[:, i, :] = feature_data[i:i + n_sequences]
    
    y[:] = target_data[seq_length:]
    
    end_time = time.time()
    print(f"Sequence creation completed in {end_time - start_time:.2f} seconds")
    
    return X, y

def prepare_data_for_lstm(file_path, seq_length=16, test_size=0.2, random_state=42, cache_dir="../data/cache"):
    """
    Prepare data for LSTM model
    
    Parameters:
    -----------
    file_path : str
        Path to CSV file with features
    seq_length : int
        Number of time steps for LSTM sequences
    test_size : float
        Proportion of data to use for testing
    random_state : int
        Random seed for reproducibility
    cache_dir : str
        Directory to store cached data
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, scaler, feature_list)
    """
    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)
    
    # Create a cache filename based on parameters
    cache_file = f"{cache_dir}/prepared_data_seq{seq_length}.pkl"
    
    # If cache file exists, load from cache
    if os.path.exists(cache_file):
        print(f"Loading prepared data from cache: {cache_file}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Convert DateTime to datetime and set as index
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df.set_index('DateTime', inplace=True)
    
    # Create target variable
    df = create_target(df)
    print(f"Created target variable. Data shape: {df.shape}")
    
    # Define features - use all available features except DateTime (which is now the index)
    exclude_cols = ['Target']
    features = [col for col in df.columns if col not in exclude_cols]
    
    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])
    
    # Create sequences
    print(f"Creating input sequences with length {seq_length}...")
    X, y = create_sequences_vectorized(df, features, 'Target', seq_length)
    
    # Split data into training and test sets
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    # Cache the prepared data
    print(f"Saving prepared data to cache: {cache_file}")
    with open(cache_file, 'wb') as f:
        pickle.dump((X_train, X_test, y_train, y_test, scaler, features), f)
    
    return X_train, X_test, y_train, y_test, scaler, features

if __name__ == "__main__":
    # Adjust file path as needed for your environment
    file_path = "../data/processed/EURUSD_with_features.csv"
    X_train, X_test, y_train, y_test, scaler, features = prepare_data_for_lstm(file_path)
    
    # Print data summary
    print("\nData Preparation Complete!")
    print(f"Features used ({len(features)}): {', '.join(features)}")
    print(f"Training sequences: {X_train.shape[0]}")
    print(f"Testing sequences: {X_test.shape[0]}")
    print(f"Sequence length: {X_train.shape[1]}")
    print(f"Number of features: {X_train.shape[2]}")
    
    # Save scaler separately for later use in deployment
    with open("../models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Feature scaler saved to ../models/scaler.pkl")
