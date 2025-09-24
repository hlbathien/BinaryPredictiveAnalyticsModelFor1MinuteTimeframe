import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import math
import time
import logging
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Define device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyperparameters
WINDOW_SIZE = 120  # 240 M1 candles = 4 hours of data
BATCH_SIZE = 512
LEARNING_RATE = 0.001
NUM_EPOCHS = 100
EMBEDDING_DIM = 128
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 4
DROPOUT = 0.5
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 50 

# Define bias factors for each feature group
PRICE_BIAS = 1.0      # OHLC price data
VOLUME_BIAS = 0.8     # Volume data
TREND_BIAS = 1.5      # Trend indicators (EMAs, MACD)
OSCILLATOR_BIAS = 1.2 # Oscillators (RSI, CCI)
VOLATILITY_BIAS = 1.3 # Volatility indicators (Bollinger Bands)

# Feature group mapping
FEATURE_GROUP_BIAS = {
    'Open': PRICE_BIAS, 'High': PRICE_BIAS, 'Low': PRICE_BIAS, 'Close': PRICE_BIAS,
    'EMA_7': TREND_BIAS, 'EMA_14': TREND_BIAS, 
    'RSI_4': OSCILLATOR_BIAS,
    'MACD_Line': TREND_BIAS, 'MACD_Signal': TREND_BIAS, 'MACD_Histogram': TREND_BIAS,
    'BB_High': VOLATILITY_BIAS, 'BB_Mid': VOLATILITY_BIAS, 'BB_Low': VOLATILITY_BIAS,
    'OBV': VOLUME_BIAS, 'OBV_MA_20': VOLUME_BIAS,
    'ADX_14': TREND_BIAS, 'ADX_Pos': TREND_BIAS, 'ADX_Neg': TREND_BIAS,
    'CCI_7': OSCILLATOR_BIAS,
    'Direction': PRICE_BIAS
}

# Feature groups - Updated to include technical indicators and remove specified features
NUMERICAL_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'EMA_7', 'EMA_14', 'RSI_4', 'MACD_Line', 
    'MACD_Signal', 'MACD_Histogram', 'BB_High', 'BB_Mid', 'BB_Low', 'OBV', 
    'OBV_MA_20', 'ADX_14', 'ADX_Pos', 'ADX_Neg', 'CCI_7'
]
CATEGORICAL_FEATURES = ['Direction']  # Removed all signal features: RSI_Signal, BB_Signal, CCI_Signal, ADX_Signal
DERIVED_FEATURES = []  # Removed CCWSD, Median_Size, and Wick_to_Size_Ratio
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + DERIVED_FEATURES

class FinancialDataset(Dataset):
    def __init__(self, features, targets, feature_means=None, feature_stds=None):
        """
        Initialize dataset with optional on-the-fly standardization
        
        Args:
            features: Feature array
            targets: Target labels
            feature_means: Mean values for standardization (optional)
            feature_stds: Standard deviation values for standardization (optional)
        """
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.feature_means = feature_means
        self.feature_stds = feature_stds
        
    def __len__(self):
        return len(self.targets)
    
    def __getitem__(self, idx):
        features = self.features[idx]
        
        # Apply on-the-fly standardization if means and stds are provided
        if self.feature_means is not None and self.feature_stds is not None:
            # Standardize features (avoid division by zero)
            safe_stds = torch.where(self.feature_stds > 0, self.feature_stds, 1.0)
            features = (features - self.feature_means) / safe_stds
            
        return features, self.targets[idx]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class RelativePositionTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, batch_first=True):
        super(RelativePositionTransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        
        # Create relative position bias table and indices
        self.max_seq_len = 512  # Maximum sequence length
        self.nhead = nhead
        # Initialize relative position bias table
        self.rel_pos_bias_table = nn.Parameter(
            torch.zeros((2 * self.max_seq_len - 1, nhead))
        )
        # Initialize indices for retrieving relative position biases
        self.register_buffer(
            "rel_pos_indices",
            self._get_rel_pos_indices(self.max_seq_len)
        )
        # Initialize relative position bias table with small random values
        nn.init.xavier_uniform_(self.rel_pos_bias_table)
        
    def _get_rel_pos_indices(self, seq_len):
        """Generate relative position indices for seq_len x seq_len matrix"""
        pos_indices = torch.arange(seq_len, device='cpu').unsqueeze(1).expand(-1, seq_len)
        rel_pos = pos_indices - pos_indices.transpose(0, 1)
        # Shift to make all indices positive
        rel_pos += (self.max_seq_len - 1)
        return rel_pos
    
    def get_rel_pos_bias(self, seq_len):
        """Get relative position bias for current sequence length"""
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length ({seq_len}) exceeds maximum length ({self.max_seq_len})")
        # Get appropriate section of the precomputed indices
        rel_pos_indices = self.rel_pos_indices[:seq_len, :seq_len]
        # Get relative position biases from the table
        rel_pos_bias = self.rel_pos_bias_table[rel_pos_indices.reshape(-1)]
        rel_pos_bias = rel_pos_bias.reshape(seq_len, seq_len, -1)  # [seq_len, seq_len, num_heads]
        # Expand for batch size and rearrange for attention shape
        rel_pos_bias = rel_pos_bias.permute(2, 0, 1)  # [num_heads, seq_len, seq_len]
        return rel_pos_bias
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        seq_len = src.size(1)
        # Get relative position bias
        rel_pos_bias = self.get_rel_pos_bias(seq_len)
        # Create or update attn_mask to include relative position bias
        # Shape of rel_pos_bias: [num_heads, seq_len, seq_len]
        if src_mask is None:
            # Create a new mask from the bias
            # We need to use the same dtype as src
            attn_mask = torch.zeros(seq_len, seq_len, dtype=src.dtype, device=src.device)
        else:
            # Use the provided mask
            attn_mask = src_mask
            
        # Self-attention block without attn_bias parameter
        src2, _ = self.self_attn(src, src, src, 
                                attn_mask=attn_mask, 
                                key_padding_mask=src_key_padding_mask,
                                need_weights=False)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # Feed-forward block
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class RelativePositionTransformerEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, nhead, num_layers, dropout=0.1):
        super(RelativePositionTransformerEncoder, self).__init__()
        self.embedding = nn.Linear(input_dim, embedding_dim)
        # Create stack of encoder layers with relative position bias
        self.layers = nn.ModuleList([
            RelativePositionTransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=nhead,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embedding_dim)
        
    def forward(self, src, mask=None, src_key_padding_mask=None):
        # Project inputs to embedding dimension
        output = self.embedding(src)
        # Apply encoder layers sequentially
        for layer in self.layers:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        # Apply final normalization
        output = self.norm(output)
        return output

class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, nhead, num_layers, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.embedding = nn.Linear(input_dim, embedding_dim)
        self.pos_encoder = PositionalEncoding(embedding_dim)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=embedding_dim, 
            nhead=nhead, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
    def forward(self, src):
        src = self.embedding(src)
        src = self.pos_encoder(src)
        return self.transformer_encoder(src)

class FeatureBiasedAttention(nn.Module):
    def __init__(self, feature_names, feature_group_bias):
        super(FeatureBiasedAttention, self).__init__()
        # Create a tensor of bias factors matching the feature order
        self.feature_biases = torch.ones(len(feature_names))
        for i, feature in enumerate(feature_names):
            if feature in feature_group_bias:
                self.feature_biases[i] = feature_group_bias[feature]
        
        # Register as buffer so it's saved with the model
        self.register_buffer('bias_factors', self.feature_biases)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, features]
        # Apply feature biases by multiplying each feature by its bias factor
        # Expand bias_factors to match batch dimensions
        bias_expanded = self.bias_factors.view(1, 1, -1).expand(x.size(0), x.size(1), -1)
        return x * bias_expanded

class FinancialTransformer(nn.Module):
    def __init__(self, input_dim, embedding_dim, num_heads, num_encoder_layers, dropout, feature_names=None):
        super(FinancialTransformer, self).__init__()
        
        # Add feature biasing if feature names are provided
        self.feature_biasing = None
        if feature_names and len(feature_names) > 0:
            self.feature_biasing = FeatureBiasedAttention(feature_names, FEATURE_GROUP_BIAS)
        
        # Replace the standard encoder with the relative position encoder
        self.encoder = RelativePositionTransformerEncoder(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            nhead=num_heads,
            num_layers=num_encoder_layers,
            dropout=dropout
        )
        
        # Add WDD-specific processing branch
        self.wdd_processor = nn.Sequential(
            nn.Linear(1, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, embedding_dim),
            nn.Tanh()
        )
        
        # Modified classifier that uses both the transformer output and WDD directly
        self.feature_combiner = nn.Linear(embedding_dim * 2, embedding_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 3)  # Changed to 3-class classification
        )
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, features]
        
        # Apply feature biasing if available
        if self.feature_biasing is not None:
            # Apply bias only to the base features, excluding window metrics
            base_feature_count = x.shape[2] - 2
            x_base = x[:, :, :base_feature_count]
            x_metrics = x[:, :, base_feature_count:]
            
            # Apply biasing to base features
            x_base = self.feature_biasing(x_base)
            
            # Recombine with window metrics
            x = torch.cat([x_base, x_metrics], dim=2)
        
        # Extract WDD feature - it's the last dimension in our feature vector
        # The +1 is because we added window_range and WDD as additional features
        base_feature_count = x.shape[2] - 2
        wdd_values = x[:, -1, base_feature_count + 1].unsqueeze(1)  # Extract WDD values
        
        # Process the sequence through the transformer
        encoded = self.encoder(x)
        # Use the representation of the last token for classification
        seq_features = encoded[:, -1, :]
        
        # Process WDD separately with its dedicated network
        wdd_features = self.wdd_processor(wdd_values)
        
        # Combine sequence features with WDD features (concatenation)
        combined_features = torch.cat([seq_features, wdd_features], dim=1)
        combined_features = self.feature_combiner(combined_features)
        
        # Apply heavy attention to WDD-informed features
        return self.classifier(combined_features)

class WDDBiasedLoss(nn.Module):
    def __init__(self, wdd_bias_factor=3.0):
        super(WDDBiasedLoss, self).__init__()
        self.base_criterion = nn.CrossEntropyLoss(reduction='none')
        self.wdd_bias_factor = wdd_bias_factor
        
    def forward(self, outputs, targets, wdd_values):
        # Basic cross entropy loss
        base_loss = self.base_criterion(outputs, targets)
        
        # Apply WDD bias - increase loss importance for samples with strong WDD signals
        # WDD close to 0 or 1 indicates strong directional bias
        wdd_strength = torch.abs(wdd_values - 0.5) * 2  # Scale to [0, 1]
        wdd_weights = 1.0 + (self.wdd_bias_factor - 1.0) * wdd_strength
        
        # Weight the loss by WDD strength
        weighted_loss = base_loss * wdd_weights.squeeze()
        return weighted_loss.mean()

def load_and_preprocess_data(file_path):
    """Load and preprocess the financial data"""
    logger.info(f"Loading data from {file_path}")
    
    # Load data
    try:
        df = pd.read_csv(file_path, parse_dates=['DateTime'])
        logger.info(f"Loaded data with columns: {df.columns.tolist()}")    
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise
    
    # Check for required columns and create them if missing
    if 'Direction' not in df.columns:
        logger.info("Creating 'Direction' column from price data")
        df['Direction'] = np.where(df['Close'] > df['Open'], 1, 
                                  np.where(df['Close'] < df['Open'], -1, 0))
    
    # Create all derived features in preprocessing stage
    logger.info("Creating derived features")
    
    # Handle missing values
    numerical_features = [col for col in NUMERICAL_FEATURES if col in df.columns]
    df[numerical_features] = df[numerical_features].ffill().bfill()
    
    # Handle outliers using Winsorization (vectorized)
    logger.info("Applying Winsorization using vectorized operations")
    means = df[numerical_features].mean()
    stds = df[numerical_features].std()
    lower_bounds = means - 3 * stds
    upper_bounds = means + 3 * stds
    df[numerical_features] = df[numerical_features].clip(lower=lower_bounds, upper=upper_bounds, axis=1)
    
    # Create target variable - modified for 5-minute prediction system
    # 1: 5-min ahead Close > 5-min ahead Open, 0: 5-min ahead Close = 5-min ahead Open, -1: 5-min ahead Close < 5-min ahead Open
    next_open = df['Open'].shift(-1)  # Look 5 candles ahead
    next_close = df['Close'].shift(-5)  # Look 5 candles ahead
    df['Target'] = np.where(next_close > next_open, 1, 
                          np.where(next_close == next_open, 0, -1))
    
    # Convert -1 values to class 2 for model compatibility (0, 1, 2 instead of -1, 0, 1)
    df['Target'] = df['Target'].replace(-1, 2)
    df = df.dropna(subset=['Target'])
    
    # Ensure we only use the specified columns for training
    keep_columns = ['DateTime'] + NUMERICAL_FEATURES + CATEGORICAL_FEATURES + DERIVED_FEATURES + ['Target']
    df = df[keep_columns]
    
    # Train-validation-test split (70-15-15)
    train_size = int(0.8 * len(df))
    val_size = int(0.1 * len(df))
    
    df_train = df.iloc[:train_size]
    df_val = df.iloc[train_size:train_size+val_size]
    df_test = df.iloc[train_size+val_size:]
    
    # Calculate means and stds for numerical features from training data only
    # (but don't transform the data yet - will do on-the-fly in the dataset)
    numerical_features = [col for col in NUMERICAL_FEATURES if col in df.columns]
    feature_means = df_train[numerical_features].mean()
    feature_stds = df_train[numerical_features].std()
    logger.info("Calculated feature statistics for on-the-fly standardization")
    
    return df_train, df_val, df_test, feature_means, feature_stds

class FinancialSequenceDataset(Dataset):
    """Dataset that creates time series windows on-the-fly"""
    def __init__(self, df, window_size, feature_means=None, feature_stds=None):
        """
        Initialize dataset with dataframe and window parameters
        
        Args:
            df: DataFrame with financial data
            window_size: Size of sliding window
            feature_means: Mean values for standardization (optional)
            feature_stds: Standard deviation values for standardization (optional)
        """
        self.df = df
        self.window_size = window_size
        self.feature_means = feature_means
        self.feature_stds = feature_stds
        
        # Dynamically determine available features
        self.numerical_features = [col for col in NUMERICAL_FEATURES if col in df.columns]
        self.categorical_features = [col for col in CATEGORICAL_FEATURES if col in df.columns]
        self.available_derived = [col for col in DERIVED_FEATURES if col in df.columns]
        
        # All features to use - base features plus derived features
        self.features = self.numerical_features + self.categorical_features + self.available_derived
        
        # Calculate dimensions information
        self.base_feature_count = len(self.features)
        self.window_metrics_count = 2  # window_range and WDD
        self.total_feature_dim = self.base_feature_count + self.window_metrics_count
        
        # Valid indices that have enough history and a target
        self.valid_indices = list(range(window_size, len(df)))
        
        logger.info(f"Created dataset with {len(self)} windows, window size {window_size}, "
                   f"{self.base_feature_count} base features + {self.window_metrics_count} window metrics")
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        # Map dataset index to dataframe index
        df_idx = self.valid_indices[idx]
        
        # Extract the window
        window_start = df_idx - self.window_size
        window = self.df.iloc[window_start:df_idx]
        
        # Get base features for the current window
        base_features = window[self.features].values
        
        # Calculate window-specific metrics
        window_range = window['High'].max() - window['Low'].min()
        
        # Calculate WDD (Window Dominant Direction)
        direction_counts = window['Direction'].value_counts()
        up_candles = direction_counts.get(1, 0)
        neutral_candles = direction_counts.get(0, 0)
        total_non_neutral = self.window_size - neutral_candles
        wdd = up_candles / total_non_neutral if total_non_neutral > 0 else 0.5
        
        # Create a features array with window metrics
        window_with_metrics = np.zeros((self.window_size, self.total_feature_dim), dtype=np.float32)
        window_with_metrics[:, :self.base_feature_count] = base_features
        window_with_metrics[:, self.base_feature_count] = window_range
        window_with_metrics[:, self.base_feature_count + 1] = wdd  # Add WDD as a window metric
        
        # Get target value
        target = self.df.iloc[df_idx]['Target']
        
        # Convert to tensors
        features_tensor = torch.tensor(window_with_metrics, dtype=torch.float32)
        target_tensor = torch.tensor(target, dtype=torch.long)
        
        # Apply on-the-fly standardization if means and stds are provided
        if self.feature_means is not None and self.feature_stds is not None:
            # Standardize only the numerical features in the same positions
            for i, feature in enumerate(self.numerical_features):
                if feature in self.feature_means and feature in self.feature_stds:
                    mean = self.feature_means[feature]
                    std = max(self.feature_stds[feature], 1e-6)  # Avoid division by zero
                    # Find the position of this feature in the sequence
                    feature_idx = self.features.index(feature)
                    features_tensor[:, feature_idx] = (features_tensor[:, feature_idx] - mean) / std
        
        return features_tensor, target_tensor
    
    # Add these methods to make the class picklable for multiprocessing
    def __getstate__(self):
        """Custom method for pickle to only serialize what's needed"""
        state = self.__dict__.copy()
        return state
    
    def __setstate__(self, state):
        """Custom method for pickle to restore state"""
        self.__dict__.update(state)

def create_sequences(df, window_size):
    """
    Legacy function - use FinancialSequenceDataset instead for memory efficiency
    """
    logger.warning("create_sequences is deprecated - use FinancialSequenceDataset for on-the-fly generation")
    dataset = FinancialSequenceDataset(df, window_size)
    X, y = [], []
    for i in range(len(dataset)):
        features, target = dataset[i]
        X.append(features.numpy())
        y.append(target.item())
    return np.array(X), np.array(y)

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    high_conf_preds = []
    high_conf_targets = []
    
    # Add tqdm progress bar
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for batch_idx, (data, target) in enumerate(progress_bar):
        data, target = data.to(device), target.to(device)
        
        # Extract WDD values for the WDD-biased loss function
        base_feature_count = data.shape[2] - 2
        wdd_values = data[:, -1, base_feature_count + 1].unsqueeze(1)
        
        optimizer.zero_grad()
        output = model(data)
        
        # Use WDD-biased loss if criterion is WDDBiasedLoss
        if isinstance(criterion, WDDBiasedLoss):
            loss = criterion(output, target, wdd_values)
        else:
            loss = criterion(output, target)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate probabilities and get predictions
        probs = torch.softmax(output, dim=1)
        preds = output.argmax(dim=1)
        
        # Store all predictions and targets for metrics
        all_probs.extend(probs.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(target.detach().cpu().numpy())
        
        # Store high confidence predictions and targets (confidence > 0.6 for any class)
        max_probs, _ = torch.max(probs, dim=1)
        high_conf_mask = max_probs >= 0.6
        high_conf_preds.extend(preds[high_conf_mask].detach().cpu().numpy())
        high_conf_targets.extend(target[high_conf_mask].detach().cpu().numpy())
        
        # Update progress bar with current loss
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics for all predictions
    accuracy = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='weighted')
    
    # Calculate metrics for high confidence predictions
    high_conf_accuracy = accuracy_score(high_conf_targets, high_conf_preds) if len(high_conf_targets) > 0 else 0
    return avg_loss, accuracy, f1, high_conf_accuracy, len(high_conf_targets)/len(all_targets) if len(all_targets) > 0 else 0

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    high_conf_preds = []
    high_conf_targets = []
    
    # Add tqdm progress bar
    progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)
    
    with torch.no_grad():
        for data, target in progress_bar:
            data, target = data.to(device), target.to(device)
            
            # Extract WDD values for the WDD-biased loss function
            base_feature_count = data.shape[2] - 2
            wdd_values = data[:, -1, base_feature_count + 1].unsqueeze(1)
            
            output = model(data)
            
            # Use WDD-biased loss if criterion is WDDBiasedLoss
            if isinstance(criterion, WDDBiasedLoss):
                loss = criterion(output, target, wdd_values)
            else:
                loss = criterion(output, target)
                        
            total_loss += loss.item()
            
            # Calculate probabilities and get predictions
            probs = torch.softmax(output, dim=1)
            preds = output.argmax(dim=1)
            
            # Store all predictions and targets for metrics
            all_probs.extend(probs.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(target.detach().cpu().numpy())
            
            # Store high confidence predictions and targets
            max_probs, _ = torch.max(probs, dim=1)
            high_conf_mask = max_probs >= 0.6
            high_conf_preds.extend(preds[high_conf_mask].detach().cpu().numpy())
            high_conf_targets.extend(target[high_conf_mask].detach().cpu().numpy())
            
            # Update progress bar with current loss
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate standard metrics (modified for multi-class)
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, average='weighted')
    recall = recall_score(all_targets, all_preds, average='weighted')
    f1 = f1_score(all_targets, all_preds, average='weighted')
    
    # For multi-class, use ROC AUC with OvR strategy
    all_probs_array = np.array(all_probs).reshape(len(all_targets), -1)
    auc = roc_auc_score(all_targets, all_probs_array, multi_class='ovr')
    
    # Calculate high confidence metrics
    high_conf_accuracy = accuracy_score(high_conf_targets, high_conf_preds) if len(high_conf_targets) > 0 else 0
    high_conf_ratio = len(high_conf_targets)/len(all_targets) if len(all_targets) > 0 else 0
    
    return avg_loss, accuracy, precision, recall, f1, auc, high_conf_accuracy, high_conf_ratio

def train_model():
    """Main function to train the model for 5-minute prediction"""
    # Load and preprocess data
    data_path = "../data/processed/data_M1_technical.csv"  # Updated to use technical indicators file
    df_train, df_val, df_test, feature_means, feature_stds = load_and_preprocess_data(data_path)
    
    # Create on-the-fly datasets
    train_dataset = FinancialSequenceDataset(df_train, WINDOW_SIZE, feature_means, feature_stds)
    val_dataset = FinancialSequenceDataset(df_val, WINDOW_SIZE, feature_means, feature_stds)
    test_dataset = FinancialSequenceDataset(df_test, WINDOW_SIZE, feature_means, feature_stds)
    
    logger.info(f"Created datasets - Training: {len(train_dataset)}, Validation: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create dataloaders with num_workers=0 to avoid multiprocessing issues
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=6)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=6)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=6)
    
    # Get feature dimension from the dataset
    feature_dim = train_dataset.total_feature_dim
    logger.info(f"Using input dimension: {feature_dim}")
    
    # Get feature names from the dataset for feature biasing
    feature_names = train_dataset.features
    
    # Initialize model with feature names
    model = FinancialTransformer(
        input_dim=feature_dim,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dropout=DROPOUT,
        feature_names=feature_names
    ).to(device)
    
    logger.info(f"Using feature biasing with {len(feature_names)} features")
    
    # Define loss function and optimizer - use WDD-biased loss
    # criterion = nn.CrossEntropyLoss()  # Original loss
    criterion = WDDBiasedLoss(wdd_bias_factor=2.0)  # Heavy bias toward WDD (factor of 5)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop with early stopping
    best_val_loss = float('inf')  # Track best validation loss
    best_high_conf_acc = 0  # Still track best high confidence accuracy, but don't use for model selection
    best_model = model.state_dict().copy()
    patience_counter = 0
    logger.info("Starting training...")
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        
        # Train
        train_loss, train_acc, train_f1, train_high_conf_acc, train_high_conf_ratio = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss, val_acc, val_precision, val_recall, val_f1, val_auc, val_high_conf_acc, val_high_conf_ratio = evaluate(
            model, val_loader, criterion, device
        )
        
        epoch_time = time.time() - start_time
        
        logger.info(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
                   f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, High-Conf Acc: {train_high_conf_acc:.4f} ({train_high_conf_ratio*100:.1f}%) | "
                   f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, High-Conf Acc: {val_high_conf_acc:.4f} ({val_high_conf_ratio*100:.1f}%), F1: {val_f1:.4f} | "
                   f"Time: {epoch_time:.2f}s")
        
        # Early stopping check - now based on validation loss instead of high confidence accuracy
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_high_conf_acc = val_high_conf_acc  # Still record this for reporting
            best_model = model.state_dict().copy()
            patience_counter = 0
            
            # Save best model - updated path for M5 model
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_model_M5.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': best_model,
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'val_high_conf_accuracy': val_high_conf_acc,
                'val_high_conf_ratio': val_high_conf_ratio,
                'val_f1': val_f1,
                'feature_means': feature_means.to_dict() if hasattr(feature_means, 'to_dict') else feature_means,
                'feature_stds': feature_stds.to_dict() if hasattr(feature_stds, 'to_dict') else feature_stds,
                'wdd_bias_factor': criterion.wdd_bias_factor if hasattr(criterion, 'wdd_bias_factor') else 1.0
            }, save_path)
            logger.info(f"Best model (5-min prediction) saved with validation loss: {val_loss:.4f}, high-conf accuracy: {val_high_conf_acc:.4f} ({val_high_conf_ratio*100:.1f}% samples)")
        else:
            patience_counter += 1
            
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            logger.info(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    # Load best model and evaluate on test set
    model.load_state_dict(best_model)
    test_loss, test_acc, test_precision, test_recall, test_f1, test_auc, test_high_conf_acc, test_high_conf_ratio = evaluate(
        model, test_loader, criterion, device
    )
    logger.info(f"Test Results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}, "
               f"Precision: {test_precision:.4f}, Recall: {test_recall:.4f}, "
               f"F1: {test_f1:.4f}, AUC: {test_auc:.4f}, "
               f"High-Conf Accuracy: {test_high_conf_acc:.4f} ({test_high_conf_ratio*100:.1f}% samples)")
    
    # Save test results
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'test_high_conf_accuracy': test_high_conf_acc,
        'test_high_conf_ratio': test_high_conf_ratio,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'test_auc': test_auc
    }
    
    # Plot accuracy and loss history (if training history was tracked)
    plt.figure(figsize=(10, 6))
    plt.title("Performance Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Value")
    plt.bar(results.keys(), results.values())
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_results.png'))
    
    return model, results

if __name__ == "__main__":
    model, results = train_model()