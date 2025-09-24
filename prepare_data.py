import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt


def prepare_data(
    input_path='../data/processed/EURUSD_with_features.csv',
    sequence_length=60,
    train_split=0.8,
    random_state=42
):
    """
    Prepare data by:
      1. Loading
      2. Creating binary labels
      3. Splitting into train/test
      4. Scaling features on train only
      5. Creating sequences

    Returns:
      X_train, X_test, y_train, y_test, scaler, features
    """
    # Load data
    df = pd.read_csv(input_path, parse_dates=['DateTime'])

    # Create binary target (next close > current)
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna().reset_index(drop=True)

    # Select features
    features = [f for f in [
        'Open', 'High', 'Low', 'Close', 'Volume', 'Spread',
        'RSI', 'MA50', 'MACD', 'MACD_Signal',
        'isAsia', 'isLondon', 'isNewYork'
    ] if f in df.columns]

    # Prepare arrays for sequences and targets
    X, y = [], []
    for i in range(sequence_length, len(df)):
        X.append(df[features].iloc[i-sequence_length:i].values)
        y.append(df['Target'].iloc[i])  # predict step i

    X = np.array(X)
    y = np.array(y)

    # Train/test split
    num_samples = len(X)
    train_size = int(train_split * num_samples)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    # Scale features: fit on train, transform both
    scaler = MinMaxScaler()
    s_train = scaler.fit_transform(
        X_train.reshape(-1, X_train.shape[-1])
    )
    s_test = scaler.transform(
        X_test.reshape(-1, X_test.shape[-1])
    )
    X_train = s_train.reshape(X_train.shape)
    X_test  = s_test.reshape(X_test.shape)

    return X_train, X_test, y_train, y_test, scaler, features


def save_prepared_data(X_train, X_test, y_train, y_test, output_dir='../data/prepared'):
    """
    Save prepared data to numpy files
    """
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    print(f"Saved prepared data to {output_dir}")


def plot_class_distribution(y_train, y_test, output_dir='../plots'):
    """
    Plot and save class distribution
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].bar(['Down (0)', 'Up (1)'], [sum(y_train==0), sum(y_train==1)])
    ax[0].set_title('Training Set Class Distribution')
    ax[1].bar(['Down (0)', 'Up (1)'], [sum(y_test==0), sum(y_test==1)])
    ax[1].set_title('Testing Set Class Distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_distribution.png'))
    print(f"Saved class distribution plot to {output_dir}")


if __name__ == '__main__':
    # Prepare data
    X_train, X_test, y_train, y_test, scaler, features = prepare_data()
    # Save and plot
    save_prepared_data(X_train, X_test, y_train, y_test)
    plot_class_distribution(y_train, y_test)
    print("Data preparation complete!")