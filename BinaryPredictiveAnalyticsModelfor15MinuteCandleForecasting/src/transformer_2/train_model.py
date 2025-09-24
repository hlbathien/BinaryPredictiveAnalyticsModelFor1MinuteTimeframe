import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, 
    ModelCheckpoint, 
    ReduceLROnPlateau,
    LearningRateScheduler
)

def positional_encoding(seq_len, d_model):
    position = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis]
    div_term = tf.exp(tf.range(0, d_model, 2, dtype=tf.float32) * 
                     (-np.log(10000.0) / d_model))
    pe = tf.zeros((seq_len, d_model))
    pe = tf.tensor_scatter_nd_update(
        pe,
        tf.stack([tf.range(seq_len)[:, tf.newaxis]] * 2, axis=-1),
        tf.sin(position * div_term)
    )
    pe = tf.tensor_scatter_nd_update(
        pe,
        tf.stack([tf.range(seq_len)[:, tf.newaxis]] * 2, axis=-1) + [0, 1],
        tf.cos(position * div_term)
    )
    return pe[tf.newaxis, ...]

class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, attention_dropout=0.1, ff_dropout=0.1):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads, embed_dim, dropout=attention_dropout)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation='gelu'),
            layers.Dropout(ff_dropout),
            layers.Dense(embed_dim)
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(ff_dropout)
        self.dropout2 = layers.Dropout(ff_dropout)

    def call(self, inputs):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        return self.layernorm2(out1 + ffn_output)

def build_transformer_model(input_shape, num_heads=8, ff_dim=512, num_layers=6):
    inputs = layers.Input(shape=input_shape)
    x = layers.Dense(128)(inputs)  # Feature embedding
    
    # Add positional encoding
    seq_len = input_shape[0]
    pe = positional_encoding(seq_len, 128)
    x = x + pe
    
    # Transformer blocks
    for _ in range(num_layers):
        x = TransformerBlock(128, num_heads, ff_dim)(x)
    
    # Temporal attention pooling
    context_vector = layers.GlobalAveragePooling1D()(x)
    context_vector = layers.Dense(64, activation='gelu')(context_vector)
    outputs = layers.Dense(1, activation='sigmoid')(context_vector)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

def lr_schedule(epoch):
    if epoch < 10:
        return 1e-4
    elif epoch < 30:
        return 5e-5
    else:
        return 1e-5

def train_model():
    # Load data
    X_train = np.load('X_train.npy')
    X_val = np.load('X_val.npy')
    y_train = np.load('y_train.npy')
    y_val = np.load('y_val.npy')

    # Model configuration
    model = build_transformer_model(
        input_shape=X_train.shape[1:],
        num_heads=8,
        ff_dim=512,
        num_layers=6
    )

    # Compile with class weighting
    model.compile(
        optimizer=Adam(1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    # Callbacks
    callbacks = [
        EarlyStopping(patience=15, restore_best_weights=True),
        ModelCheckpoint('best_model.h5', save_best_only=True),
        ReduceLROnPlateau(factor=0.5, patience=5),
        LearningRateScheduler(lr_schedule)
    ]

    # Train with memory-efficient settings
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=128,
        epochs=100,
        callbacks=callbacks,
        verbose=1
    )

    model.save('final_model.h5')

if __name__ == '__main__':
    tf.keras.utils.set_random_seed(42)
    train_model()