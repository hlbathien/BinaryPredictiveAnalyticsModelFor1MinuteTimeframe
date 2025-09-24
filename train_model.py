import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# Import data utilities
from prepare_data import prepare_data, save_prepared_data, plot_class_distribution


def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))  # default tanh
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_model(
    seq_len=60,
    epochs=50,
    batch_size=32,
    train_split=0.8,
    random_state=42
):
    # Prepare and load data
    X_train, X_test, y_train, y_test, scaler, features = prepare_data(
        sequence_length=seq_len,
        train_split=train_split,
        random_state=random_state
    )

    # Optionally save prepared data again
    save_prepared_data(X_train, X_test, y_train, y_test)
    plot_class_distribution(y_train, y_test)

    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")

    input_shape = X_train.shape[1:]
    model = build_model(input_shape)

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
        ModelCheckpoint(
            '../models/lstm_checkpoint.keras',  # Updated to use .keras extension
            monitor='val_loss',
            save_best_only=True
        )
    ]

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=callbacks
    )

    loss, acc = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss:.4f}, Test Accuracy: {acc:.4f}")

    os.makedirs('../models', exist_ok=True)
    model.save('../models/lstm_model.keras')  # Updated to use .keras extension
    print("Model saved to ../models/lstm_model.keras")

    return model, history


if __name__ == '__main__':
    np.random.seed(42)
    tf.random.set_seed(42)
    train_model()