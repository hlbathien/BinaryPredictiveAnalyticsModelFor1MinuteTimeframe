import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

def prepare_data(data_path, sequence_length=96, test_size=0.15):
    # Load and sort data
    data = pd.read_csv(data_path)
    data['DateTime'] = pd.to_datetime(data['DateTime'])
    data = data.sort_values('DateTime').reset_index(drop=True)

    # Create target
    data['target'] = (data['Close'].shift(-1) > data['Close']).astype(int)
    data = data.dropna(subset=['target'])
    
    # Separate features and target
    y = data['target'].values
    X = data.drop(columns=['DateTime', 'target'])
    
    # Identify feature types
    numerical_cols = [col for col in X.columns if not (col.startswith('hour_') or col.startswith('is'))]
    one_hot_cols = [col for col in X.columns if (col.startswith('hour_') or col.startswith('is'))]
    
    # Scale numerical features
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X[numerical_cols])
    X_oh = X[one_hot_cols].values.astype(np.float32)
    
    # Combine features
    X_combined = np.hstack([X_num, X_oh])
    
    # Create sequences with temporal ordering
    X_sequences = []
    y_sequences = []
    for i in range(len(X_combined) - sequence_length):
        X_sequences.append(X_combined[i:i+sequence_length])
        y_sequences.append(y[i+sequence_length])
    
    # Convert to numpy arrays
    X_sequences = np.array(X_sequences, dtype=np.float32)
    y_sequences = np.array(y_sequences, dtype=np.float32)
    
    # Time-based split
    split_idx = int(len(X_sequences) * (1 - test_size))
    
    # Save datasets
    np.save('X_train.npy', X_sequences[:split_idx])
    np.save('X_val.npy', X_sequences[split_idx:])
    np.save('y_train.npy', y_sequences[:split_idx])
    np.save('y_val.npy', y_sequences[split_idx:])
    joblib.dump(scaler, 'scaler.gz')

if __name__ == '__main__':
    prepare_data('data.csv')