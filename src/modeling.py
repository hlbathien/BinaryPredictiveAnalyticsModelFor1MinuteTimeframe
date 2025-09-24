import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras import mixed_precision
import os
from tqdm import tqdm
import pickle
from joblib import Parallel, delayed
import time
import math

def load_data(file_path="../data/processed/data_with_features.csv"):
    """
    Load the dataset with features
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file with features
    
    Returns:
    --------
    pandas.DataFrame
        Loaded data with DateTime index
    """
    df = pd.read_csv(file_path)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df.set_index('DateTime', inplace=True)
    print(f"Loaded data with shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    return df

def create_sequences(data, features, target, seq_length=10):
    """
    Create sequences for LSTM input
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing features and target
    features : list
        List of feature column names
    target : str
        Target column name
    seq_length : int
        Number of time steps in each sequence
    
    Returns:
    --------
    tuple
        (X, y) where X is the sequence data and y is the target labels
    """
    X, y = [], []
    for i in tqdm(range(len(data) - seq_length), desc="Creating sequences"):
        X.append(data[features].iloc[i:i+seq_length].values)
        y.append(data[target].iloc[i+seq_length])
    
    return np.array(X), np.array(y)

def create_sequences_vectorized(data, features, target, seq_length=10):
    """
    Create sequences for LSTM input using vectorized operations (much faster)
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing features and target
    features : list
        List of feature column names
    target : str
        Target column name
    seq_length : int
        Number of time steps in each sequence
    
    Returns:
    --------
    tuple
        (X, y) where X is the sequence data and y is the target labels
    """
    # Convert features to numpy array for faster processing
    feature_data = data[features].values
    target_data = data[target].values
    
    # Total number of sequences
    n_sequences = len(data) - seq_length
    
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

def create_sequences_parallel(data, features, target, seq_length=10, n_jobs=-1, batch_size=1000):
    """
    Create sequences in parallel for LSTM input
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing features and target
    features : list
        List of feature column names
    target : str
        Target column name
    seq_length : int
        Number of time steps in each sequence
    n_jobs : int
        Number of jobs for parallel processing (-1 for all cores)
    batch_size : int
        Size of batches for parallel processing
    
    Returns:
    --------
    tuple
        (X, y) where X is the sequence data and y is the target labels
    """
    # Convert features to numpy array for faster processing
    feature_data = data[features].values
    target_data = data[target].values
    
    # Total number of sequences
    n_sequences = len(data) - seq_length
    
    def process_batch(start_idx, end_idx):
        X_batch = np.zeros((end_idx - start_idx, seq_length, len(features)))
        y_batch = np.zeros(end_idx - start_idx)
        
        for i in range(end_idx - start_idx):
            X_batch[i] = feature_data[start_idx + i:start_idx + i + seq_length]
            y_batch[i] = target_data[start_idx + i + seq_length]
        
        return X_batch, y_batch
    
    # Create batch indices
    batch_starts = list(range(0, n_sequences, batch_size))
    batch_ends = [min(start + batch_size, n_sequences) for start in batch_starts]
    
    print(f"Processing {len(batch_starts)} batches in parallel...")
    start_time = time.time()
    
    # Process batches in parallel
    results = Parallel(n_jobs=n_jobs)(
        delayed(process_batch)(start, end) 
        for start, end in zip(batch_starts, batch_ends)
    )
    
    # Combine results
    X_batches, y_batches = zip(*results)
    X = np.vstack(X_batches)
    y = np.concatenate(y_batches)
    
    end_time = time.time()
    print(f"Parallel sequence creation completed in {end_time - start_time:.2f} seconds")
    
    return X, y

def prepare_data(df, seq_length=10, test_size=0.2, random_state=42, use_cache=True, cache_dir="../data/cache", 
                 use_subset=None, method='vectorized', n_jobs=-1):
    """
    Prepare data for LSTM model
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with features and target
    seq_length : int
        Number of time steps for LSTM sequences
    test_size : float
        Proportion of data to use for testing
    random_state : int
        Random seed for reproducibility
    use_cache : bool
        Whether to use cached data if available
    cache_dir : str
        Directory to store cached data
    use_subset : int or None
        If not None, use only the first n rows of data for faster processing
    method : str
        Method for sequence creation ('vectorized', 'parallel', or 'loop')
    n_jobs : int
        Number of jobs for parallel processing (-1 for all cores)
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, scaler)
    """
    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)
    
    # Create a cache filename based on parameters
    subset_str = f"_subset{use_subset}" if use_subset else ""
    cache_file = f"{cache_dir}/prepared_data_seq{seq_length}{subset_str}.pkl"
    
    # If using cache and cache file exists, load from cache
    if use_cache and os.path.exists(cache_file):
        print(f"Loading prepared data from cache: {cache_file}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    # Use subset if specified
    if use_subset is not None and use_subset < len(df):
        print(f"Using subset of {use_subset} rows out of {len(df)}")
        df = df.iloc[:use_subset].copy()
    
    # Define features and target
    price_features = ['Open', 'High', 'Low', 'Close']
    technical_features = ['sma_20', 'rsi_14', 'bb_high', 'bb_low', 'return_1', 'return_5']
    features = price_features + technical_features
    target = 'Target'
    
    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])
    
    # Create sequences based on the selected method
    print(f"Creating input sequences using {method} method...")
    if method == 'vectorized':
        X, y = create_sequences_vectorized(df, features, target, seq_length)
    elif method == 'parallel':
        X, y = create_sequences_parallel(df, features, target, seq_length, n_jobs=n_jobs)
    else:  # 'loop'
        X, y = create_sequences(df, features, target, seq_length)
    
    # Split data into training and test sets
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    # Cache the prepared data
    if use_cache:
        print(f"Saving prepared data to cache: {cache_file}")
        with open(cache_file, 'wb') as f:
            pickle.dump((X_train, X_test, y_train, y_test, scaler), f)
    
    return X_train, X_test, y_train, y_test, scaler

def build_lstm_model(input_shape, units=50, dropout=0.2):
    """
    Build LSTM model for binary classification
    
    Parameters:
    -----------
    input_shape : tuple
        Shape of input data (sequence_length, n_features)
    units : int
        Number of LSTM units
    dropout : float
        Dropout rate
    
    Returns:
    --------
    keras.Model
        Compiled LSTM model
    """
    model = Sequential()
    model.add(LSTM(units=units, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(dropout))
    model.add(LSTM(units=units))
    model.add(Dropout(dropout))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    return model

def create_tf_dataset(X, y, batch_size=32, buffer_size=1000, shuffle=True):
    """
    Create a TensorFlow Dataset for efficient batching
    
    Parameters:
    -----------
    X : numpy.ndarray
        Input features
    y : numpy.ndarray
        Target labels
    batch_size : int
        Batch size for training
    buffer_size : int
        Buffer size for shuffling
    shuffle : bool
        Whether to shuffle the dataset
        
    Returns:
    --------
    tf.data.Dataset
        TensorFlow dataset object
    """
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size)
    
    dataset = dataset.cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    return dataset

def generate_sequences_incrementally(data, features, target, seq_length=10, batch_size=5000):
    """
    Generate sequences incrementally to reduce memory usage
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing features and target
    features : list
        List of feature column names
    target : str
        Target column name
    seq_length : int
        Number of time steps in each sequence
    batch_size : int
        Number of sequences to generate at once
    
    Returns:
    --------
    generator
        Yields batches of (X, y) sequences
    """
    # Convert features to numpy array for faster processing
    feature_data = data[features].values
    target_data = data[target].values
    
    # Total number of sequences
    n_sequences = len(data) - seq_length
    n_batches = math.ceil(n_sequences / batch_size)
    
    print(f"Generating sequences in {n_batches} batches...")
    
    for batch_idx in range(n_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, n_sequences)
        batch_size_actual = end_idx - start_idx
        
        X_batch = np.zeros((batch_size_actual, seq_length, len(features)))
        y_batch = np.zeros(batch_size_actual)
        
        for i in range(batch_size_actual):
            X_batch[i] = feature_data[start_idx + i:start_idx + i + seq_length]
            y_batch[i] = target_data[start_idx + i + seq_length]
        
        yield X_batch, y_batch

def prepare_data_incremental(df, seq_length=10, test_size=0.2, random_state=42, 
                             use_subset=None, batch_size=1000):
    """
    Prepare data incrementally for LSTM model
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with features and target
    seq_length : int
        Number of time steps for LSTM sequences
    test_size : float
        Proportion of data to use for testing
    random_state : int
        Random seed for reproducibility
    use_subset : int or None
        If not None, use only the first n rows of data for faster processing
    batch_size : int
        Batch size for incremental processing
    
    Returns:
    --------
    dict
        Dictionary with data generators and metadata
    """
    # Use subset if specified
    if use_subset is not None and use_subset < len(df):
        print(f"Using subset of {use_subset} rows out of {len(df)}")
        df = df.iloc[:use_subset].copy()
    
    # Define features and target
    price_features = ['Open', 'High', 'Low', 'Close']
    technical_features = ['sma_20', 'rsi_14', 'bb_high', 'bb_low', 'return_1', 'return_5']
    features = price_features + technical_features
    target = 'Target'
    
    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])
    
    # Split data into training and test sets (just the indices)
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    print(f"Training data rows: {len(train_df)}")
    print(f"Test data rows: {len(test_df)}")
    
    # Calculate total number of sequences
    n_train_sequences = len(train_df) - seq_length
    n_test_sequences = len(test_df) - seq_length
    
    # Create train generator
    train_gen = lambda: generate_sequences_incrementally(
        train_df, features, target, seq_length, batch_size
    )
    
    # Create test generator
    test_gen = lambda: generate_sequences_incrementally(
        test_df, features, target, seq_length, batch_size
    )
    
    return {
        'train_generator': train_gen,
        'test_generator': test_gen,
        'n_train_sequences': n_train_sequences,
        'n_test_sequences': n_test_sequences,
        'n_features': len(features),
        'seq_length': seq_length,
        'scaler': scaler
    }

def train_model(X_train, y_train, X_test, y_test, epochs=20, batch_size=32):
    """
    Train the LSTM model
    
    Parameters:
    -----------
    X_train, y_train : numpy.ndarray
        Training data and labels
    X_test, y_test : numpy.ndarray
        Test data and labels
    epochs : int
        Number of training epochs
    batch_size : int
        Batch size for training
    
    Returns:
    --------
    tuple
        (model, history)
    """
    print("Building LSTM model...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_lstm_model(input_shape)
    
    # Create TensorFlow datasets for more efficient training
    train_dataset = create_tf_dataset(X_train, y_train, batch_size=batch_size)
    test_dataset = create_tf_dataset(X_test, y_test, batch_size=batch_size, shuffle=False)
    
    # Create directory for model checkpoints
    checkpoint_dir = "../models/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Add callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=f"{checkpoint_dir}/model_checkpoint_{{epoch:02d}}.h5",
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            save_weights_only=False,
            verbose=1
        )
    ]
    
    print(f"Training model for up to {epochs} epochs (with early stopping and checkpointing)...")
    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=test_dataset,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def train_model_incremental(data_info, epochs=20, batch_size=32):
    """
    Train the LSTM model using incremental data loading
    
    Parameters:
    -----------
    data_info : dict
        Dictionary with data generators and metadata from prepare_data_incremental
    epochs : int
        Number of training epochs
    batch_size : int
        Batch size for training
    
    Returns:
    --------
    tuple
        (model, history)
    """
    print("Building LSTM model...")
    input_shape = (data_info['seq_length'], data_info['n_features'])
    model = build_lstm_model(input_shape)
    
    # Create directory for model checkpoints
    checkpoint_dir = "../models/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Add callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=f"{checkpoint_dir}/model_checkpoint_{{epoch:02d}}.h5",
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            save_weights_only=False,
            verbose=1
        )
    ]
    
    # Calculate steps per epoch
    steps_per_epoch = math.ceil(data_info['n_train_sequences'] / batch_size)
    validation_steps = math.ceil(data_info['n_test_sequences'] / batch_size)
    
    print(f"Training model for up to {epochs} epochs with {steps_per_epoch} steps per epoch...")
    
    # Generate TensorFlow datasets for each epoch
    def generate_tf_dataset(generator, batch_size):
        for X_batch, y_batch in generator():
            # Create TF dataset for this batch
            dataset = tf.data.Dataset.from_tensor_slices((X_batch, y_batch))
            dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
            yield dataset
    
    def generate_batches(generator, batch_size):
        while True:  # Add this infinite loop
            gen = generator()  # Create a fresh generator
            for X_batch, y_batch in gen:
                yield X_batch, y_batch

    history = model.fit(
        generate_batches(data_info['train_generator'], batch_size),
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=generate_batches(data_info['test_generator'], batch_size),
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model
    
    Parameters:
    -----------
    model : keras.Model
        Trained LSTM model
    X_test, y_test : numpy.ndarray
        Test data and labels
    
    Returns:
    --------
    dict
        Evaluation metrics
    """
    # Predict probabilities
    print("Making predictions on test data...")
    y_pred_prob = model.predict(X_test, verbose=1)
    # Convert probabilities to binary predictions
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    return {
        'accuracy': accuracy,
        'y_pred': y_pred,
        'y_pred_prob': y_pred_prob
    }

def plot_training_history(history):
    """
    Plot training history
    
    Parameters:
    -----------
    history : keras.callbacks.History
        Training history
    """
    # Create directory for plots if it doesn't exist
    plot_dir = "../models/plots"
    os.makedirs(plot_dir, exist_ok=True)
    
    # Plot training & validation accuracy
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/training_history.png")
    plt.close()
    
    print(f"Training history plot saved to {plot_dir}/training_history.png")

def save_model(model, model_name="lstm_model"):
    """
    Save the trained model
    
    Parameters:
    -----------
    model : keras.Model
        Trained model to save
    model_name : str
        Name for the saved model
    """
    # Create models directory if it doesn't exist
    model_dir = "../models"
    os.makedirs(model_dir, exist_ok=True)
    
    # Add .keras extension if not present
    if not (model_name.endswith('.keras') or model_name.endswith('.h5')):
        model_name = f"{model_name}.keras"  # Add the recommended extension
    
    # Save model
    model_path = f"{model_dir}/{model_name}"
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    return model_path

def main():
    """
    Main function to run the modeling process
    """
    mixed_precision.set_global_policy('mixed_float16')
    steps = ["Loading data", "Preparing data", "Building and training model", 
             "Evaluating model", "Plotting training history", "Saving model"]
    
    with tqdm(total=len(steps), desc="Overall progress") as pbar:
        pbar.set_description(f"Step 1: {steps[0]}")
        df = load_data()
        pbar.update(1)
        
        pbar.set_description(f"Step 2: {steps[1]}")
        seq_length = 10  # Number of time steps for sequences
        
        # Choose between regular processing or incremental processing
        use_incremental = True  # Set to True to use incremental processing
        
        if use_incremental:
            # Use incremental data processing
            data_info = prepare_data_incremental(
                df,
                seq_length=seq_length,
                test_size=0.2,
                # use_subset=10000,  # Uncomment to use a subset for quick testing
                batch_size=1000
            )
            pbar.update(1)
            
            pbar.set_description(f"Step 3: {steps[2]}")
            model, history = train_model_incremental(data_info, epochs=20, batch_size=32)
            pbar.update(1)
            
            # For evaluation, we need to create a test dataset
            X_test_list, y_test_list = [], []
            for X_batch, y_batch in data_info['test_generator']():
                X_test_list.append(X_batch)
                y_test_list.append(y_batch)
            X_test = np.vstack(X_test_list)
            y_test = np.concatenate(y_test_list)
        else:
            # Use regular data processing
            X_train, X_test, y_train, y_test, scaler = prepare_data(    
                df, 
                seq_length=seq_length,
                use_cache=True,
                # use_subset=10000,  # Uncomment to use a subset for quick testing
                method='vectorized',
                n_jobs=-1
            )
            pbar.update(1)
            
            pbar.set_description(f"Step 3: {steps[2]}")
            model, history = train_model(X_train, y_train, X_test, y_test, epochs=20)
            pbar.update(1)
        
        pbar.set_description(f"Step 4: {steps[3]}")
        results = evaluate_model(model, X_test, y_test)
        pbar.update(1)
        
        pbar.set_description(f"Step 5: {steps[4]}")
        plot_training_history(history)
        pbar.update(1)
        
        pbar.set_description(f"Step 6: {steps[5]}")
        save_model(model)
        pbar.update(1)
    
    print("\nModeling process completed!")

if __name__ == "__main__":
    main()
