#!/usr/bin/env python3
"""
train_model.py

Loads preprocessed data, builds a Transformer encoder model, and trains it to classify
whether the next candle is up or down. Employs positional encoding, multi-head attention,
and advanced training techniques (learning rate warmup, early stopping, etc.).
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

def get_positional_encoding(seq_len, d_model):
    """
    Compute positional encoding for a sequence of length seq_len and feature dimension d_model.
    Based on the sine/cosine formula.
    """
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angle_rads = pos * angle_rates
    # apply sin to even indices; cos to odd indices
    pos_encoding = np.zeros((seq_len, d_model))
    pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(pos_encoding[np.newaxis, ...], dtype=tf.float32)

class PositionalEncoding(layers.Layer):
    """
    Layer that adds positional encoding to the inputs.
    """
    def __init__(self, seq_len, d_model):
        super().__init__()
        self.pos_encoding = get_positional_encoding(seq_len, d_model)
    def call(self, x):
        # x has shape (batch, seq_len, d_model)
        return x + self.pos_encoding

class TransformerBlock(layers.Layer):
    """
    Single Transformer encoder block: multi-head self-attention, dropout, layer norm, and feed-forward.
    """
    def __init__(self, head_size, num_heads, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=head_size, dropout=dropout_rate)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        
        # Feed-forward network
        self.ffn = keras.Sequential([
            layers.Conv1D(filters=ff_dim, kernel_size=1, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Conv1D(filters=head_size * num_heads, kernel_size=1),  # output dim matches input dim
        ])
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

    def call(self, inputs, training=False):
        attn_output = self.attn(inputs, inputs, training=training)   # self-attention
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.norm1(inputs + attn_output)                      # residual + norm
        
        ffn_output = self.ffn(out1, training=training)
        out2 = self.norm2(out1 + ffn_output)                         # residual + norm
        return out2

def build_transformer_model(input_shape, num_heads=4, ff_dim=128, num_blocks=3,
                            dropout_rate=0.1):
    """
    Build a Transformer-based classifier model.
    """
    seq_len, feature_dim = input_shape
    inputs = keras.Input(shape=(seq_len, feature_dim), dtype=tf.float32)
    
    # Positional encoding addition
    x = PositionalEncoding(seq_len, feature_dim)(inputs)
    
    # Transformer encoder blocks
    for _ in range(num_blocks):
        x = TransformerBlock(head_size=feature_dim//num_heads, num_heads=num_heads,
                             ff_dim=ff_dim, dropout_rate=dropout_rate)(x)
    
    # Pooling and output
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    # Binary classification output
    outputs = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    
    model = keras.Model(inputs, outputs, name='TransformerTimeSeries')
    return model

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Train Transformer on time-series data.')
    parser.add_argument('--data_dir', type=str, default='./', help='Directory with prepared .npy data')
    parser.add_argument('--batch_size', type=int, default=64, help='Training batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Max training epochs')
    parser.add_argument('--log_dir', type=str, default='logs', help='Directory for TensorBoard/logs')
    parser.add_argument('--model_dir', type=str, default='model', help='Directory to save model and checkpoints')
    args = parser.parse_args()

    # Enable mixed precision for faster training on GPU (if available)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')  # performs computations in float16:contentReference[oaicite:6]{index=6}

    # Load data
    X_train = np.load(os.path.join(args.data_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(args.data_dir, 'y_train.npy'))
    X_val   = np.load(os.path.join(args.data_dir, 'X_val.npy'))
    y_val   = np.load(os.path.join(args.data_dir, 'y_val.npy'))
    X_test  = np.load(os.path.join(args.data_dir, 'X_test.npy'))
    y_test  = np.load(os.path.join(args.data_dir, 'y_test.npy'))
    print("Data shapes:", X_train.shape, X_val.shape, X_test.shape)

    # Build datasets with tf.data for efficient pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(buffer_size=10000).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # Build and compile model
    model = build_transformer_model(input_shape=X_train.shape[1:], num_heads=4, ff_dim=128, num_blocks=3, dropout_rate=0.1)
    # Learning rate schedule: cosine decay with warmup
    total_steps = args.epochs * (len(X_train) // args.batch_size)
    warmup_steps = int(0.1 * total_steps)
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0,
        decay_steps=max(total_steps - warmup_steps, 1),
        alpha=0.0,
        warmup_steps=warmup_steps,
        warmup_target=3e-4
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)  # clip gradients by norm:contentReference[oaicite:7]{index=7}
    model.compile(optimizer=optimizer,
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    # Prepare callbacks
    os.makedirs(args.model_dir, exist_ok=True)
    callbacks = []
    # Early stopping
    callbacks.append(keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True))
    # Model checkpoint (save best)
    checkpoint_path = os.path.join(args.model_dir, 'best_model.h5')
    callbacks.append(keras.callbacks.ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss'))
    # TensorBoard logs
    callbacks.append(keras.callbacks.TensorBoard(log_dir=args.log_dir))
    # CSV logging
    callbacks.append(keras.callbacks.CSVLogger(os.path.join(args.log_dir, 'train_log.csv')))

    # Train the model
    model.fit(train_ds,
              validation_data=val_ds,
              epochs=args.epochs,
              callbacks=callbacks)

    # Evaluate on test set
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save the final model
    final_model_path = os.path.join(args.model_dir, 'trained_model.h5')
    model.save(final_model_path)
    print(f"Saved trained model to {final_model_path}")

if __name__ == "__main__":
    main()
