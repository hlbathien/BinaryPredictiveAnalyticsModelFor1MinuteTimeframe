import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess(csv_path, seq_length=60, test_size=0.2, val_size=0.1, seed=42):
    # Load data
    df = pd.read_csv(csv_path, parse_dates=['DateTime'])
    df.sort_values('DateTime', inplace=True)

    # Generate label: next Close up or down
    df['next_close'] = df['Close'].shift(-1)
    df.dropna(inplace=True)
    df['label'] = (df['next_close'] > df['Close']).astype(int)
    df.drop(['next_close'], axis=1, inplace=True)

    # Drop DateTime for features
    features = df.drop(['DateTime', 'label'], axis=1).values
    labels = df['label'].values

    # Scale features
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    # Save scaler for inference
    np.save('scaler.npy', scaler.mean_)
    np.save('scale_factor.npy', scaler.scale_)

    # Build sequences
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i+seq_length])
        y.append(labels[i+seq_length-1])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    # Train/val/test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size+val_size, random_state=seed, shuffle=False)
    rel_val = val_size / (test_size+val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_val, random_state=seed, shuffle=False)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def make_tf_dataset(X, y, batch_size=64, shuffle_buffer=10000):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.shuffle(shuffle_buffer)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

# Example usage
if __name__ == '__main__':
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_and_preprocess('data.csv')
    train_ds = make_tf_dataset(X_train, y_train)
    val_ds = make_tf_dataset(X_val, y_val)
    test_ds = make_tf_dataset(X_test, y_test)
    # save datasets using TFRecord if needed
    tf.data.experimental.save(train_ds, 'train_ds')
    tf.data.experimental.save(val_ds, 'val_ds')
    tf.data.experimental.save(test_ds, 'test_ds')
