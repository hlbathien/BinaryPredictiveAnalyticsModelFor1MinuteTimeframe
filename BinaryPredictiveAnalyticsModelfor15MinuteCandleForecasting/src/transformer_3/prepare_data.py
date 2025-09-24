#!/usr/bin/env python3
"""
prepare_data.py

Loads candlestick CSV data, generates binary 'up/down' labels, creates rolling-window sequences,
normalizes features, and splits into train/validation/test sets. Saves arrays for TensorFlow.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

def load_and_label_data(csv_path):
    # Load data from CSV. Assumes specified columns exist.
    df = pd.read_csv(csv_path, parse_dates=['DateTime'])
    # Sort by DateTime in case it's not sorted
    df = df.sort_values('DateTime').reset_index(drop=True)

    # Label: 1 if next Close > current Close, else 0.
    # Shift Close upward: last label will be NaN and dropped.
    df['Label'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna(subset=['Label']).reset_index(drop=True)
    return df

def create_sequences(df, window_size=32, feature_cols=None):
    """
    Create rolling-window sequences of features and corresponding labels.
    Each sequence uses 'window_size' consecutive candles, label is for the last candle of the sequence.
    """
    if feature_cols is None:
        # Assume all columns except DateTime and Label are features
        # Drop DateTime and Label from features
        feature_cols = [col for col in df.columns if col not in ['DateTime', 'Label']]
    
    features = df[feature_cols].values
    labels = df['Label'].values.astype(np.int32)
    num_samples = len(df) - window_size + 1
    X = np.zeros((num_samples, window_size, len(feature_cols)), dtype=np.float32)
    y = np.zeros((num_samples,), dtype=np.int32)
    
    for i in range(num_samples):
        X[i] = features[i:i + window_size]
        # Label for this sequence corresponds to the last candle of the window
        y[i] = labels[i + window_size - 1]
    
    return X, y, feature_cols

def normalize_features(X_train, X_val, X_test):
    """
    Fit a StandardScaler on the training features and apply to train/val/test.
    Assumes X_* are NumPy arrays of shape (samples, window, features).
    """
    # Reshape to 2D: (num_samples * window, num_features)
    nsamples, window, nfeatures = X_train.shape
    X_flat = X_train.reshape(-1, nfeatures)
    
    scaler = StandardScaler()
    scaler.fit(X_flat)  # Fit only on training data
    
    # Apply scaling
    def scale_array(X):
        s = X.shape
        X = X.reshape(-1, nfeatures)
        X = scaler.transform(X)
        return X.reshape(s)
    
    X_train_scaled = scale_array(X_train)
    X_val_scaled   = scale_array(X_val)
    X_test_scaled  = scale_array(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def split_data(X, y, train_ratio=0.8, val_ratio=0.1):
    """
    Split data chronologically into train/validation/test subsets.
    """
    num_samples = X.shape[0]
    train_end = int(num_samples * train_ratio)
    val_end = train_end + int(num_samples * val_ratio)
    
    X_train = X[:train_end]
    y_train = y[:train_end]
    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    X_test = X[val_end:]
    y_test = y[val_end:]
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def save_data(X_train, y_train, X_val, y_val, X_test, y_test, out_dir):
    """
    Save datasets to disk (NumPy format). Creates output directory if needed.
    """
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(out_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(out_dir, 'X_val.npy'),   X_val)
    np.save(os.path.join(out_dir, 'y_val.npy'),   y_val)
    np.save(os.path.join(out_dir, 'X_test.npy'),  X_test)
    np.save(os.path.join(out_dir, 'y_test.npy'),  y_test)
    print(f"Saved train/val/test sets to {out_dir}")

def main():
    # Use hardcoded defaults instead of command-line arguments
    class Args:
        def __init__(self):
            self.input_csv = './data.csv'
            self.output_dir = './'
            self.window_size = 32
    
    args = Args()

    # Load and label data
    df = load_and_label_data(args.input_csv)
    print("Loaded data:", df.shape, "columns:", df.columns.tolist())

    # Create sequences
    X, y, feature_cols = create_sequences(df, window_size=args.window_size)
    print(f"Created {X.shape[0]} sequences of shape ({args.window_size}, {len(feature_cols)})")

    # Split into train/val/test chronologically
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, train_ratio=0.8, val_ratio=0.1)
    print(f"Train/Val/Test shapes: {X_train.shape}, {X_val.shape}, {X_test.shape}")

    # Normalize features using only training data statistics
    X_train, X_val, X_test, scaler = normalize_features(X_train, X_val, X_test)
    print("Feature normalization complete. Sample mean (train set):",
          np.mean(X_train.reshape(-1, X_train.shape[-1]), axis=0)[:3])

    # Save processed datasets
    save_data(X_train, y_train, X_val, y_val, X_test, y_test, args.output_dir)

if __name__ == "__main__":
    main()
