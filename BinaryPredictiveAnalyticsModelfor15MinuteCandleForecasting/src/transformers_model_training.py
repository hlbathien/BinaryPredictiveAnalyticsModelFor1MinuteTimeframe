import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
import seaborn as sns
from datetime import datetime
import logging
import math

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configure GPU memory growth to avoid OOM errors
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for device in physical_devices:
        tf.config.experimental.set_memory_growth(device, True)
    logger.info(f"Found {len(physical_devices)} GPU(s), memory growth enabled")
else:
    logger.info("No GPU found, using CPU")

class Time2Vec(layers.Layer):
    """
    Learnable temporal encoding that captures multiple periodic patterns in time series data.
    Improvement over fixed sinusoidal encodings.
    """
    def __init__(self, output_dim, kernel_initializer="glorot_uniform"):
        super(Time2Vec, self).__init__()
        self.output_dim = output_dim
        self.kernel_initializer = kernel_initializer
        
    def build(self, input_shape):
        # Linear projection
        self.weight_linear = self.add_weight(
            name='weight_linear',
            shape=(1,),
            initializer=self.kernel_initializer,
            trainable=True)
        
        self.bias_linear = self.add_weight(
            name='bias_linear',
            shape=(1,),
            initializer='zeros',
            trainable=True)
        
        # Periodic component
        self.weight_periodic = self.add_weight(
            name='weight_periodic',
            shape=(1, self.output_dim-1),
            initializer=self.kernel_initializer,
            trainable=True)
        
        self.bias_periodic = self.add_weight(
            name='bias_periodic',
            shape=(self.output_dim-1,),
            initializer='zeros',
            trainable=True)
        
    def call(self, inputs):
        # Expand dims for broadcasting
        original_shape = tf.shape(inputs)
        inputs = tf.reshape(inputs, [-1, original_shape[-1]])
        
        # Linear part (pass-through with learnable weight/bias)
        linear_part = self.weight_linear * inputs + self.bias_linear
        
        # Periodic part (sine with learnable freq/phase)
        periodic_part = tf.sin(tf.matmul(inputs, self.weight_periodic) + self.bias_periodic)
        
        # Concatenate linear and periodic parts
        outputs = tf.concat([linear_part, periodic_part], axis=-1)
        
        # Reshape to original tensor shape with new feature dim
        return tf.reshape(outputs, [original_shape[0], original_shape[1], self.output_dim])

class FeatureLevelAttention(layers.Layer):
    """
    Attention mechanism that learns importance weights for different feature types.
    Helps model focus on the most predictive signals (e.g., RSI vs Bollinger Bands).
    """
    def __init__(self, feature_groups):
        super(FeatureLevelAttention, self).__init__()
        self.feature_groups = feature_groups
        
    def build(self, input_shape):
        self.feature_weights = self.add_weight(
            name='feature_weights',
            shape=(len(self.feature_groups),),
            initializer='ones',
            trainable=True
        )
        
    def call(self, inputs):
        # Apply attention weights to each feature group
        result = []
        start_idx = 0
        
        for i, group_size in enumerate(self.feature_groups):
            # Get the attention weight for this feature group
            attention_weight = tf.nn.softplus(self.feature_weights[i])
            
            # Apply the weight to the feature group
            end_idx = start_idx + group_size
            feature_group = inputs[:, :, start_idx:end_idx]
            weighted_group = feature_group * attention_weight
            
            result.append(weighted_group)
            start_idx = end_idx
            
        # Concatenate all weighted features
        return tf.concat(result, axis=-1)

class LinearAttention(layers.Layer):
    """
    Linear complexity O(N) attention that scales better for long sequences.
    Based on kernelized attention approximation.
    """
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super(LinearAttention, self).__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = layers.Dense(inner_dim * 3, use_bias=False)
        self.to_out = layers.Dense(dim)
        self.dropout = layers.Dropout(dropout)
        
    def call(self, x, training=None):
        b, n, d = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        qkv = self.to_qkv(x)
        qkv = tf.reshape(qkv, (b, n, 3, self.heads, -1))
        qkv = tf.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Apply ELU activation for positive values (kernel trick)
        q = tf.nn.elu(q) + 1.0
        k = tf.nn.elu(k) + 1.0
        
        # Linear attention computation
        k_cumsum = tf.cumsum(k, axis=2)
        context = tf.einsum('bhnd,bhne->bhde', k, v)
        out = tf.einsum('bhnd,bhde->bhne', q, context)
        out = out / (tf.einsum('bhnd,bhnd->bhn', q, k_cumsum)[..., tf.newaxis] + 1e-8)
        
        # Merge heads
        out = tf.reshape(out, (b, n, -1))
        out = self.to_out(out)
        return self.dropout(out, training=training)

class EnhancedTransformerBlock(layers.Layer):
    """
    Enhanced transformer block with linear attention and improved regularization
    """
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, stochastic_depth_rate=0.1):
        super(EnhancedTransformerBlock, self).__init__()
        self.att = LinearAttention(embed_dim, heads=num_heads, dim_head=embed_dim // num_heads, dropout=dropout_rate)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),  # Using GELU instead of ReLU
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
        self.stochastic_depth_rate = stochastic_depth_rate
        
    def stochastic_depth(self, inputs, training):
        """Apply stochastic depth to randomly drop blocks during training"""
        if training:
            # Random chance to skip this layer completely
            if tf.random.uniform(shape=()) < self.stochastic_depth_rate:
                return inputs
        return inputs
        
    def call(self, inputs, training=None):
        # Apply stochastic depth
        if self.stochastic_depth_rate > 0:
            attend_out = self.stochastic_depth(self.att(self.layernorm1(inputs), training), training) 
            inputs = inputs + self.dropout1(attend_out, training=training)
            
            ffn_out = self.stochastic_depth(self.ffn(self.layernorm2(inputs)), training)
            return inputs + self.dropout2(ffn_out, training=training)
        else:
            # Standard path without stochastic depth
            attend_out = self.att(self.layernorm1(inputs), training) 
            inputs = inputs + self.dropout1(attend_out, training=training)
            
            ffn_out = self.ffn(self.layernorm2(inputs))
            return inputs + self.dropout2(ffn_out, training=training)

class CalendarEmbedding(layers.Layer):
    """
    Creates learnable embeddings for calendar features to capture 
    hourly, daily, and other cyclical temporal patterns
    """
    def __init__(self, max_hour=24, max_day=7, embed_dim=32):
        super(CalendarEmbedding, self).__init__()
        self.max_hour = max_hour
        self.max_day = max_day
        self.embed_dim = embed_dim
        
    def build(self, input_shape):
        # Hour embeddings
        self.hour_embedding = self.add_weight(
            name='hour_embedding',
            shape=(self.max_hour, self.embed_dim),
            initializer='random_normal',
            trainable=True
        )
        
        # Day of week embeddings
        self.day_embedding = self.add_weight(
            name='day_embedding',
            shape=(self.max_day, self.embed_dim),
            initializer='random_normal',
            trainable=True
        )
        
    def call(self, hour_indices, day_indices):
        # Get embeddings for the provided indices
        hour_embed = tf.gather(self.hour_embedding, hour_indices)
        day_embed = tf.gather(self.day_embedding, day_indices)
        
        # Combine embeddings
        return hour_embed + day_embed

def get_feature_group_sizes(feature_columns):
    """
    Helper function to get sizes of different feature groups for feature-level attention
    """
    # Define feature groups based on the feature column categories
    price_features = [col for col in feature_columns if col in ['Open', 'High', 'Low', 'Close']]
    volume_spread_features = [col for col in feature_columns if col in ['Volume', 'Spread', 'Volume_Ratio', 'Spread_Ratio']]
    tech_indicators = [col for col in feature_columns if col in ['RSI', 'MA50', 'MACD', 'MACD_Signal', 
                    'Bollinger_Upper', 'Bollinger_Middle', 'Bollinger_Lower',
                    'Stochastic_K', 'Stochastic_D']]
    higher_timeframe = [col for col in feature_columns if col in ['Daily_MA50', 'Daily_RSI', 'Daily_MACD']]
    hour_features = [col for col in feature_columns if col.startswith('hour_')]
    day_features = [col for col in feature_columns if col in ['isMonday', 'isTuesday', 'isWednesday', 'isThursday', 'isFriday', 'isSunday']]
    
    # Return sizes in a list
    group_sizes = [
        len(price_features),
        len(volume_spread_features),
        len(tech_indicators),
        len(higher_timeframe),
        len(hour_features),
        len(day_features)
    ]
    
    # Filter out empty groups
    return [size for size in group_sizes if size > 0]

class TimeEncoding(layers.Layer):
    """
    Layer that applies Time2Vec encoding to sequences.
    This separates the creation and application of time encoding,
    avoiding TensorFlow operation on KerasTensor during model construction.
    """
    def __init__(self, seq_length, embed_dim):
        super(TimeEncoding, self).__init__()
        self.seq_length = seq_length
        self.embed_dim = embed_dim
        self.time2vec = Time2Vec(embed_dim)
        
    def build(self, input_shape):
        # Create position indices tensor - will be used in call
        self.position_indices = tf.range(self.seq_length, dtype=tf.float32)
        super(TimeEncoding, self).build(input_shape)
        
    def call(self, inputs):
        # Generate time encodings for this batch
        # The time2vec will be computed once per batch using actual tensor values
        pos_indices = tf.expand_dims(self.position_indices, axis=0)  # [1, seq_length]
        pos_indices = tf.expand_dims(pos_indices, axis=-1)          # [1, seq_length, 1]
        time_encoding = self.time2vec(pos_indices)                  # [1, seq_length, embed_dim]
        
        # Broadcast to match batch size automatically
        return inputs + time_encoding

def create_enhanced_transformer_model(input_shape, feature_columns, embed_dim=256, num_heads=8, 
                                     ff_dim=512, num_layers=6, dropout_rate=0.2, 
                                     stochastic_depth_rate=0.1):
    """
    Create an enhanced transformer model with multiple improvements:
    - Time2Vec temporal embeddings
    - Feature-level attention
    - Linear attention for better scaling
    - Stochastic depth for regularization
    
    Args:
        input_shape: Tuple of (sequence_length, features)
        feature_columns: List of feature column names
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        ff_dim: Feed forward network dimension
        num_layers: Number of transformer layers
        dropout_rate: Dropout rate
        stochastic_depth_rate: Rate for stochastic depth
        
    Returns:
        Keras model
    """
    inputs = layers.Input(shape=input_shape)
    seq_length = input_shape[0]
    
    # Get feature group sizes for feature-level attention
    feature_group_sizes = get_feature_group_sizes(feature_columns)
    
    # Apply feature-level attention to focus on important signals
    x = FeatureLevelAttention(feature_group_sizes)(inputs)
    
    # Project features to embedding dimension
    x = layers.Dense(embed_dim)(x)
    
    # Use TimeEncoding layer to apply Time2Vec encoding
    # This handles the batch size issue correctly within the layer's call method
    x = TimeEncoding(seq_length, embed_dim)(x)
    
    # Apply dropout to embeddings
    x = layers.Dropout(dropout_rate)(x)
    
    # Apply stochastic depth rates that increase with depth
    for i in range(num_layers):
        # Gradually increase stochastic depth rate with depth
        layer_stochastic_rate = stochastic_depth_rate * i / num_layers
        x = EnhancedTransformerBlock(
            embed_dim, 
            num_heads, 
            ff_dim, 
            dropout_rate,
            stochastic_depth_rate=layer_stochastic_rate
        )(x)
    
    # Global average pooling instead of just taking the first token
    # This helps capture information from the entire sequence
    x = layers.GlobalAveragePooling1D()(x)
    
    # Classification head with stronger regularization
    x = layers.Dropout(dropout_rate * 1.5)(x)  # Increased dropout for classification head
    x = layers.Dense(128, activation="gelu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    
    model = keras.Model(inputs, outputs)
    return model

def load_prepared_data(data_dir):
    """
    Load the prepared data from the data directory
    """
    logger.info(f"Loading data from {data_dir}")
    
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
    
    feature_columns = pd.read_csv(os.path.join(data_dir, 'feature_columns.csv'))['feature_columns'].tolist()
    scaler = joblib.load(os.path.join(data_dir, 'feature_scaler.pkl'))
    
    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}")
    logger.info(f"y_train shape: {y_train.shape}")
    logger.info(f"y_test shape: {y_test.shape}")
    logger.info(f"Number of features: {len(feature_columns)}")
    
    # Group feature columns by type for better interpretation
    price_features = [col for col in feature_columns if col in ['Open', 'High', 'Low', 'Close']]
    volume_spread_features = [col for col in feature_columns if col in ['Volume', 'Spread', 'Volume_Ratio', 'Spread_Ratio']]
    tech_indicators = [col for col in feature_columns if col in ['RSI', 'MA50', 'MACD', 'MACD_Signal', 
                       'Bollinger_Upper', 'Bollinger_Middle', 'Bollinger_Lower',
                       'Stochastic_K', 'Stochastic_D']]
    higher_timeframe = [col for col in feature_columns if col in ['Daily_MA50', 'Daily_RSI', 'Daily_MACD']]
    hour_features = [col for col in feature_columns if col.startswith('hour_')]
    day_features = [col for col in feature_columns if col in ['isMonday', 'isTuesday', 'isWednesday', 'isThursday', 'isFriday', 'isSunday']]
    
    logger.info(f"Price features: {len(price_features)}")
    logger.info(f"Volume and spread features: {len(volume_spread_features)}")
    logger.info(f"Technical indicators: {len(tech_indicators)}")
    logger.info(f"Higher timeframe indicators: {len(higher_timeframe)}")
    logger.info(f"Hour features: {len(hour_features)}")
    logger.info(f"Day features: {len(day_features)}")
    
    return X_train, X_test, y_train, y_test, feature_columns, scaler

def create_callbacks(output_dir):
    """
    Create training callbacks including early stopping, model checkpoint, and TensorBoard
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    callbacks_dir = os.path.join(output_dir, 'callbacks')
    if not os.path.exists(callbacks_dir):
        os.makedirs(callbacks_dir)
        
    model_dir = os.path.join(output_dir, 'models')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=15,  # Increased patience for better convergence
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(model_dir, 'transformer_model_epoch_{epoch:02d}_val_acc_{val_accuracy:.4f}.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(callbacks_dir, 'logs', datetime.now().strftime("%Y%m%d-%H%M%S")),
            histogram_freq=1
        ),
        # Cosine decay with warm-up learning rate schedule
        keras.callbacks.LearningRateScheduler(cosine_decay_with_warmup)
    ]
    
    return callbacks, model_dir

def cosine_decay_with_warmup(epoch, total_epochs=100, warmup_epochs=10, initial_lr=1e-5, base_lr=3e-4, min_lr=1e-6):
    """
    Implements cosine learning rate decay with warmup.
    
    Args:
        epoch: Current epoch (0-based)
        total_epochs: Total number of epochs
        warmup_epochs: Number of warmup epochs
        initial_lr: Initial learning rate during warmup
        base_lr: Base learning rate after warmup
        min_lr: Minimum learning rate
        
    Returns:
        Learning rate for current epoch
    """
    if epoch < warmup_epochs:
        # Linear warmup
        return initial_lr + (base_lr - initial_lr) * (epoch / warmup_epochs)
    else:
        # Cosine decay
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr + (base_lr - min_lr) * cosine_decay

def plot_training_history(history, output_dir):
    """
    Plot and save training history
    """
    plt.figure(figsize=(12, 4))
    
    # Plot training & validation accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Plot training & validation loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'))
    plt.close()

def evaluate_model(model, X_test, y_test, output_dir):
    """
    Evaluate the model and generate performance metrics
    """
    # Get predictions
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Calculate metrics
    cr = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    # Print classification report
    logger.info("Classification Report:")
    logger.info(f"Accuracy: {cr['accuracy']:.4f}")
    logger.info(f"Precision: {cr['1']['precision']:.4f}")
    logger.info(f"Recall: {cr['1']['recall']:.4f}")
    logger.info(f"F1-score: {cr['1']['f1-score']:.4f}")
    
    # Save metrics to file
    with open(os.path.join(output_dir, 'model_metrics.txt'), 'w') as f:
        f.write(f"Classification Report:\n{classification_report(y_test, y_pred)}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n")
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Down', 'Up'], 
                yticklabels=['Down', 'Up'])
    plt.title('Confusion Matrix')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'))
    plt.close()
    
    # Plot Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(output_dir, 'precision_recall_curve.png'))
    plt.close()
    
    return cr, cm, roc_auc, pr_auc

def main():
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Define directories
    data_dir = '../data/prepared/'
    output_dir = '../models/transformer/'
    
    # Load prepared data
    X_train, X_test, y_train, y_test, feature_columns, scaler = load_prepared_data(data_dir)
    
    # Get the input shape
    input_shape = X_train.shape[1:]
    
    # Create enhanced model
    logger.info("Creating enhanced transformer model...")
    model = create_enhanced_transformer_model(
        input_shape=input_shape,
        feature_columns=feature_columns,
        embed_dim=256,
        num_heads=8,
        ff_dim=512,  # Reduced from 1024 for better generalization
        num_layers=6,  # Increased from 4 for deeper representations
        dropout_rate=0.2,
        stochastic_depth_rate=0.1
    )
    
    # Compile model with weight decay
    logger.info("Compiling model...")
    optimizer = keras.optimizers.AdamW(
        learning_rate=1e-5,  # Initial learning rate (will be increased by scheduler)
        weight_decay=1e-2,   # Decoupled weight decay
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7
    )
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    model.summary(print_fn=logger.info)
    
    # Create callbacks
    callbacks, model_dir = create_callbacks(output_dir)
    
    # Train model
    logger.info("Training model...")
    batch_size = 32  # Reduced from 64 for better generalization
    epochs = 150     # Increased from 100 to allow more time for convergence
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save the final model
    final_model_path = os.path.join(model_dir, 'enhanced_transformer_model_final.h5')
    model.save(final_model_path)
    logger.info(f"Final model saved to {final_model_path}")
    
    # Plot and save training history
    plot_training_history(history, output_dir)
    
    # Evaluate model
    logger.info("Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test, output_dir)
    
    logger.info("Training and evaluation completed!")
    
if __name__ == "__main__":
    main()
