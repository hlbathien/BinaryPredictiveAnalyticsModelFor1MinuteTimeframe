import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Load the data
def load_data(file_path):
    df = pd.read_csv(file_path)
    print(f"Loaded data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    return df

# Define features and target
def prepare_features_target(df):
    # Convert DateTime to pandas datetime
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    
    # Create target variable: 1 if next close > current close, 0 otherwise
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Drop the last row which has NaN target
    df = df.dropna()
    
    # Identify different types of features
    # Price-based features
    price_features = ['Open', 'High', 'Low', 'Close']
    
    # Volume and spread features
    volume_spread_features = ['Volume', 'Spread', 'Volume_Ratio', 'Spread_Ratio']
    
    # Technical indicators
    tech_indicators = ['RSI', 'MA50', 'MACD', 'MACD_Signal', 
                       'Bollinger_Upper', 'Bollinger_Middle', 'Bollinger_Lower',
                       'Stochastic_K', 'Stochastic_D']
    
    # Higher timeframe indicators
    higher_timeframe = ['Daily_MA50', 'Daily_RSI', 'Daily_MACD']
    
    # Time features (already one-hot encoded)
    hour_features = [f'hour_{i}' for i in range(24)]
    day_features = ['isMonday', 'isTuesday', 'isWednesday', 'isThursday', 'isFriday', 'isSunday']
    
    # Combine all features except DateTime and target
    feature_columns = price_features + volume_spread_features + tech_indicators + \
                     higher_timeframe + hour_features + day_features
    
    # Print feature categories for clarity
    print(f"Price features: {len(price_features)}")
    print(f"Volume and spread features: {len(volume_spread_features)}")
    print(f"Technical indicators: {len(tech_indicators)}")
    print(f"Higher timeframe indicators: {len(higher_timeframe)}")
    print(f"Hour features: {len(hour_features)}")
    print(f"Day features: {len(day_features)}")
    print(f"Total features: {len(feature_columns)}")
    
    return df, feature_columns, 'target'

# Scale features
def scale_features(df, feature_columns):
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_columns] = scaler.fit_transform(df[feature_columns])
    return df_scaled, scaler

# Create sequences with [CLS] token for transformer models
def create_sequences(df, feature_columns, target_column, seq_length=60, add_cls_token=True):
    n_features = len(feature_columns)
    xs, ys = [], []
    
    for i in range(len(df) - seq_length):
        # Extract sequence of features
        x = df.iloc[i:(i + seq_length)][feature_columns].values
        
        if add_cls_token:
            # Add a [CLS] token representation (zeros) at the beginning
            cls_token = np.zeros((1, n_features))
            x = np.vstack([cls_token, x])
        
        # Extract target at the end of the sequence
        y = df.iloc[i + seq_length][target_column]
        
        xs.append(x)
        ys.append(y)
    
    return np.array(xs), np.array(ys)

# Split data into train and test sets
def split_data(X, y, test_size=0.2):
    # Time-series split (not using random sampling)
    train_size = int(len(X) * (1 - test_size))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    return X_train, X_test, y_train, y_test

# Visualize the data distribution
def visualize_data(df, feature_columns, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Plot target distribution
    plt.figure(figsize=(10, 6))
    df['target'].value_counts().plot(kind='bar')
    plt.title('Target Distribution')
    plt.savefig(os.path.join(output_dir, 'target_distribution.png'))
    plt.close()
    
    # Plot feature histograms (for a subset of numerical features)
    num_features = feature_columns[:15]  # First 15 numerical features
    df[num_features].hist(figsize=(15, 10), bins=50)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_histograms.png'))
    plt.close()
    
    # Plot feature correlations
    plt.figure(figsize=(20, 16))
    correlation = df[feature_columns + ['target']].corr()
    mask = np.triu(correlation)
    sns.heatmap(correlation, annot=False, mask=mask, cmap='coolwarm')
    plt.title('Feature Correlations')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_correlations.png'))
    plt.close()

# Save prepared data
def save_data(X_train, X_test, y_train, y_test, output_dir, feature_columns, scaler):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    
    # Save feature columns for future use
    pd.DataFrame({'feature_columns': feature_columns}).to_csv(
        os.path.join(output_dir, 'feature_columns.csv'), index=False)
    
    # Save scaler for future use
    joblib.dump(scaler, os.path.join(output_dir, 'feature_scaler.pkl'))
    
    print(f"Data saved to {output_dir}")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

# Main function to run the data preparation pipeline
def main():
    input_file = '../data/processed/EURUSD_M15_with_features.csv'
    output_dir = '../data/prepared/'
    sequence_length = 60
    
    # Load data
    df = load_data(input_file)
    
    # Prepare features and target
    df, feature_columns, target_column = prepare_features_target(df)
    
    # Visualize the raw data
    visualize_dir = os.path.join(output_dir, 'visualizations')
    visualize_data(df, feature_columns, visualize_dir)
    
    # Scale features
    df_scaled, scaler = scale_features(df, feature_columns)
    
    # Create sequences with [CLS] token for transformer
    X, y = create_sequences(df_scaled, feature_columns, target_column, 
                           sequence_length, add_cls_token=True)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Save prepared data
    save_data(X_train, X_test, y_train, y_test, output_dir, feature_columns, scaler)
    
    print("Data preparation completed!")

if __name__ == "__main__":
    main()
