import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
import numpy as np
# Enable mixed precision
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# Positional Encoding
class PositionalEncoding(layers.Layer):
    def __init__(self, position, d_model):
        super().__init__()
        self.d_model = d_model
        # Pre-compute fixed positional encodings for efficiency
        self.pos_encoding = self._build_positional_encoding(position, d_model)
    
    def _build_positional_encoding(self, position, d_model):
        # This is done during initialization with concrete values, so NumPy is fine
        pos = np.arange(position)[:, np.newaxis]
        # Create a matrix of positions and dimensions
        i = np.arange(d_model)[np.newaxis, :]
        # Calculate angles using broadcasting
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
        angle_rads = pos * angle_rates
        
        # Apply sin to even indices and cos to odd indices
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        
        # Add batch dimension [1, position, d_model]
        pos_encoding = angle_rads[np.newaxis, ...]
        
        # Convert to tensor with float32 type for precision
        return tf.cast(pos_encoding, dtype=tf.float32)

    def call(self, x):
        # Extract sequence length from input tensor shape
        seq_len = tf.shape(x)[1]
        
        # Slice the pre-computed positional encoding to match input sequence length
        # This is a TensorFlow operation that works with symbolic shapes
        pos_enc_slice = self.pos_encoding[:, :seq_len, :]
        
        # Cast to input dtype (likely float16 with mixed precision)
        pos_enc_slice = tf.cast(pos_enc_slice, x.dtype)
        
        # Add positional encoding to input
        return x + pos_enc_slice
    
    def compute_output_shape(self, input_shape):
        # Output shape is the same as input shape
        return input_shape

# Transformer block
class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.1):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential([
            layers.Dense(dff, activation='relu'),
            layers.Dense(d_model)
        ])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(rate)
        self.drop2 = layers.Dropout(rate)

    def call(self, x, mask=None, training=False):
        # Explicitly specify query, key, value for clarity
        attn = self.att(query=x, key=x, value=x, attention_mask=mask)
        attn = self.drop1(attn, training=training)
        out1 = self.ln1(x + attn)
        
        # Pass training flag to Sequential model
        ffn_out = self.ffn(out1, training=training)
        ffn_out = self.drop2(ffn_out, training=training)
        return self.ln2(out1 + ffn_out)

# Build model
def build_transformer(seq_length, feature_dim,
                      num_layers=4, d_model=64, num_heads=4,
                      dff=256, rate=0.1):
    inputs = layers.Input(shape=(None, feature_dim), dtype=tf.float16)  # Allow dynamic sequence length
    x = layers.Dense(d_model, dtype=tf.float32)(inputs)
    x = PositionalEncoding(seq_length, d_model)(x)
    
    # Optional mask input for masked attention
    mask_input = layers.Input(shape=(1, None, None), dtype=tf.bool, name="mask")
    
    for _ in range(num_layers):
        x = TransformerBlock(d_model, num_heads, dff, rate)(x, mask=mask_input, training=True)
    
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(rate)(x)
    x = layers.Dense(d_model, activation='relu')(x)
    x = layers.Dropout(rate)(x)
    outputs = layers.Dense(1, activation='sigmoid', dtype=tf.float32)(x)
    
    # Return model with or without mask input depending on needs
    return models.Model(inputs=[inputs, mask_input], outputs=outputs)

# Learning rate scheduler with warmup
class WarmUpSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, d_model, warmup_steps=4000):
        super().__init__()
        self.d_model = tf.cast(d_model, tf.float32)
        self.warmup_steps = tf.cast(warmup_steps, tf.float32)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        # Prevent division by zero
        step = tf.maximum(step, 1e-9)
        arg1 = tf.math.rsqrt(step)
        arg2 = step * (self.warmup_steps ** -1.5)
        return tf.math.rsqrt(self.d_model) * tf.math.minimum(arg1, arg2)
    
    def get_config(self):
        # Required for serialization when saving the model
        return {
            "d_model": float(self.d_model.numpy()),
            "warmup_steps": float(self.warmup_steps.numpy())
        }

if __name__ == '__main__':
    # Load data - Note: experimental API, consider alternative in production
    # Consider tf.keras.models.load_model or tf.saved_model.load for stable APIs
    train_ds = tf.data.experimental.load('train_ds')
    val_ds = tf.data.experimental.load('val_ds')
    
    # Model params
    seq_length = 60
    feature_dim = next(iter(train_ds))[0].shape[-1]
    
    # Since we've modified the model to accept a mask, we need to adapt the data
    # This is a placeholder - actual implementation depends on your data structure
    def add_mask(x, y):
        # Create a dummy mask (None means no masking)
        mask = None
        return (x, mask), y
    
    # Apply the transformation to datasets
    train_ds = train_ds.map(add_mask)
    val_ds = val_ds.map(add_mask)

    # Build model
    model = build_transformer(seq_length, feature_dim)

    # Compile with AdamW and warmup
    lr_schedule = WarmUpSchedule(d_model=64)
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-5)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy'])

    # Callbacks
    cbs = [
        callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5),
        callbacks.ModelCheckpoint('best_model.keras', save_best_only=True)  # Use .keras extension
    ]

    # Train
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=100,
        callbacks=cbs
    )

    # Save final model in the recommended Keras format
    model.save('transformer_candle_pred.keras')
