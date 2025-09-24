import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import time

# Enable mixed precision training for faster computation on compatible GPUs
try:
    from tensorflow.keras import mixed_precision
    mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision training enabled")
except:
    print("Mixed precision training not available")

def load_prepared_data(cache_file="../data/cache/prepared_data_seq16.pkl"):
    """Load prepared data from cache file"""
    print(f"Loading prepared data from {cache_file}...")
    with open(cache_file, 'rb') as f:
        return pickle.load(f)

def build_lstm_model(input_shape, units=128, dropout=0.3):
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
    
    # First LSTM layer with return sequences
    model.add(LSTM(units=units, return_sequences=True, input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Dropout(dropout))
    
    # Second LSTM layer
    model.add(LSTM(units=units//2))
    model.add(BatchNormalization())
    model.add(Dropout(dropout))
    
    # Output layer
    model.add(Dense(1, activation='sigmoid'))
    
    # Compile model with Adam optimizer and binary cross-entropy loss
    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    
    return model

def create_callbacks(checkpoint_dir="../models/checkpoints"):
    """Create callbacks for training"""
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    callbacks = [
        # Stop training when validation loss stops improving
        EarlyStopping(
            monitor='val_loss',
            patience=30,
            restore_best_weights=True,
            verbose=1
        ),
        # Save model checkpoints
        ModelCheckpoint(
            filepath=f"{checkpoint_dir}/model_{{epoch:02d}}_{{val_accuracy:.4f}}.h5",
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=0.00001,
            verbose=1
        )
    ]
    return callbacks

def plot_training_history(history, save_path="../models/training_history.png"):
    """Plot and save training history"""
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to {save_path}")

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    # Predict on test data
    y_pred_prob = model.predict(X_test, verbose=1)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks([0, 1], ['Down', 'Up'])
    plt.yticks([0, 1], ['Down', 'Up'])
    
    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    
    plt.tight_layout()
    plt.savefig("../models/confusion_matrix.png")
    print("Confusion matrix saved to ../models/confusion_matrix.png")
    
    return y_pred, y_pred_prob

def main():
    """Main function to train the model"""
    # Set up GPU memory growth to avoid OOM errors
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Using {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"Error setting up GPU: {e}")
    
    # Load prepared data
    cache_file = "../data/cache/prepared_data_seq16.pkl"
    X_train, X_test, y_train, y_test, scaler, features = load_prepared_data(cache_file)
    
    # Build model
    print("Building LSTM model...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_lstm_model(input_shape)
    model.summary()
    
    # Train model
    print("\nTraining model...")
    callbacks = create_callbacks()
    
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=100,  # Max epochs (early stopping will prevent overfitting)
        batch_size=64,
        validation_split=0.1,  # Use 10% of training data for validation
        callbacks=callbacks,
        verbose=1
    )
    end_time = time.time()
    
    print(f"\nTraining completed in {(end_time - start_time) / 60:.2f} minutes")
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    print("\nEvaluating model on test data...")
    y_pred, y_pred_prob = evaluate_model(model, X_test, y_test)
    
    # Save model
    model_path = "../models/lstm_model.keras"
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Save test predictions for backtesting
    with open("../data/cache/test_predictions.pkl", "wb") as f:
        pickle.dump({
            "y_test": y_test,
            "y_pred": y_pred,
            "y_pred_prob": y_pred_prob
        }, f)
    print("Test predictions saved for backtesting")

if __name__ == "__main__":
    main()
