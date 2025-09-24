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
WINDOW_SIZE = 240  # 240 previous M1 candles (8 hours)
BATCH_SIZE = 256
LEARNING_RATE = 0.0001
NUM_EPOCHS = 1
EMBEDDING_DIM = 128
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 4
DROPOUT = 0.1
EARLY_STOPPING_PATIENCE = 50

# Feature groups - Updated to use only specified columns
NUMERICAL_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Size', 'Top_wick', 'Bottom_wick'
]
CATEGORICAL_FEATURES = ['Direction']
DERIVED_FEATURES = ['CCWSD', 'Median_Size']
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

class FinancialTransformer(nn.Module):
    def __init__(self, input_dim, embedding_dim, num_heads, num_encoder_layers, dropout):
        super(FinancialTransformer, self).__init__()
        self.encoder = TransformerEncoder(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            nhead=num_heads,
            num_layers=num_encoder_layers,
            dropout=dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 3)  # Changed to 3-class classification
        )
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, features]
        encoded = self.encoder(x)
        # Use the representation of the last token for classification
        out = encoded[:, -1, :]
        return self.classifier(out)

def load_and_preprocess_data(file_path, use_second_half=True):
    """Load and preprocess the financial data"""
    logger.info(f"Loading data from {file_path}")
    
    # Load data
    try:
        df = pd.read_csv(file_path, parse_dates=['DateTime'])
        logger.info(f"Loaded data with columns: {df.columns.tolist()}")
        logger.info(f"Total rows in dataset: {len(df)}")
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise
    
    # Check for required columns and create them if missing
    if 'Direction' not in df.columns:
        logger.info("Creating 'Direction' column from price data")
        df['Direction'] = np.where(df['Close'] > df['Open'], 1, 
                                  np.where(df['Close'] < df['Open'], -1, 0))
    
    if 'Top_wick' not in df.columns:
        logger.info("Creating 'Top_wick' column from price data")
        df['Top_wick'] = df['High'] - np.maximum(df['Open'], df['Close'])
    
    if 'Bottom_wick' not in df.columns:
        logger.info("Creating 'Bottom_wick' column from price data")
        df['Bottom_wick'] = np.minimum(df['Open'], df['Close']) - df['Low']
    
    if 'Size' not in df.columns:
        logger.info("Creating 'Size' column from price data")
        df['Size'] = df['High'] - df['Low']
    
    # Create all derived features in preprocessing stage
    logger.info("Creating derived features")
    
    # Create Wick feature
    df['Wick'] = df['Top_wick'] + df['Bottom_wick']
    
    # Create Wick to Size Ratio
    if df['Size'].min() > 0:
        df['Wick_to_Size_Ratio'] = df['Wick'] / df['Size']
        # Replace infinity and NaN values with 0
        df['Wick_to_Size_Ratio'].replace([np.inf, -np.inf, np.nan], 0, inplace=True)
    else:
        df['Wick_to_Size_Ratio'] = 0
    
    # Handle missing values
    numerical_features = [col for col in NUMERICAL_FEATURES if col in df.columns]
    df[numerical_features] = df[numerical_features].fillna(method='ffill').fillna(method='bfill')
    
    # Calculate CCWSD: Consecutive Candle With Same Direction (vectorized)
    logger.info("Calculating CCWSD using vectorized operations")
    df['CCWSD'] = (df['Direction'] != df['Direction'].shift()).cumsum()
    df['CCWSD'] = df.groupby('CCWSD').cumcount() + 1
    
    # Handle outliers using Winsorization (vectorized)
    logger.info("Applying Winsorization using vectorized operations")
    means = df[numerical_features].mean()
    stds = df[numerical_features].std()
    lower_bounds = means - 3 * stds
    upper_bounds = means + 3 * stds
    df[numerical_features] = df[numerical_features].clip(lower=lower_bounds, upper=upper_bounds, axis=1)
    
    # Create target variable - modified for 3-class system
    # 1: Next Close > Next Open, 0: Next Close = Next Open, -1: Next Close < Next Open
    next_open = df['Open'].shift(-1)
    next_close = df['Close'].shift(-1)
    
    df['Target'] = np.where(next_close > next_open, 1, 
                          np.where(next_close == next_open, 0, -1))
    
    # Convert -1 values to class 2 for model compatibility (0, 1, 2 instead of -1, 0, 1)
    df['Target'] = df['Target'].replace(-1, 2)
    
    df = df.dropna(subset=['Target'])

    # Ensure we only use the specified columns for training
    keep_columns = ['DateTime', 'Open', 'High', 'Low', 'Close', 'Size', 'Direction', 
                    'Top_wick', 'Bottom_wick', 'CCWSD', 'Target', 'Wick', 'Wick_to_Size_Ratio']
    for col in df.columns:
        if col not in keep_columns:
            if col in df.columns:
                df = df.drop(col, axis=1)
    
    # Modified train-validation-test split to use second half of data
    if use_second_half:
        # Calculate the midpoint of the dataset
        midpoint = len(df) // 2
        logger.info(f"Using only second half of data (rows {midpoint} to {len(df)})")
        
        # Use only the second half of the data
        df = df.iloc[midpoint:]
    
    # Now apply the regular split on the (potentially reduced) dataset
    train_size = int(0.8 * len(df))
    val_size = int(0.1 * len(df))
    
    df_train = df.iloc[:train_size]
    df_val = df.iloc[train_size:train_size+val_size]
    df_test = df.iloc[train_size+val_size:]
    
    logger.info(f"Split data into training ({len(df_train)} rows), validation ({len(df_val)} rows), and test ({len(df_test)} rows) sets")
    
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
        self.derived_cols = ['CCWSD', 'Wick', 'Wick_to_Size_Ratio']
        self.available_derived = [col for col in self.derived_cols if col in df.columns]
        
        # All features to use - base features plus derived features
        self.features = self.numerical_features + self.categorical_features + self.available_derived
        
        # Calculate dimensions information
        self.base_feature_count = len(self.features)
        self.window_metrics_count = 3  # median_size, median_wick, wdd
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
        median_size = window['Size'].median()
        median_wick = window['Wick'].median()
        
        # Calculate Window Direction Dominance (WDD)
        direction_counts = window['Direction'].value_counts()
        up_candles = direction_counts.get(1, 0)
        neutral_candles = direction_counts.get(0, 0)
        total_non_neutral = self.window_size - neutral_candles
        wdd = up_candles / total_non_neutral if total_non_neutral > 0 else 0.5
        
        # Create a features array with window metrics
        window_with_metrics = np.zeros((self.window_size, self.total_feature_dim), dtype=np.float32)
        window_with_metrics[:, :self.base_feature_count] = base_features
        window_with_metrics[:, self.base_feature_count] = median_size
        window_with_metrics[:, self.base_feature_count+1] = median_wick
        window_with_metrics[:, self.base_feature_count+2] = wdd
        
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

# No longer needed as a separate function, keeping for backward compatibility
def create_sequences(df, window_size):
    """
    Legacy function - use FinancialSequenceDataset instead for memory efficiency
    """
    logger.warning("create_sequences is deprecated - use FinancialSequenceDataset for on-the-fly generation")
    dataset = FinancialSequenceDataset(df, window_size)
    
    # Materialize all sequences (not memory efficient)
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
        
        optimizer.zero_grad()
        output = model(data)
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
            
            output = model(data)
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
    """Main function to train the model"""
    # Load and preprocess data
    data_path = "../data/processed/data_M1.csv"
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
    
    # Initialize model
    model = FinancialTransformer(
        input_dim=feature_dim,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dropout=DROPOUT
    ).to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop with early stopping
    best_val_loss = float('inf')
    best_high_conf_acc = 0  # Track best high confidence accuracy instead of loss
    best_model = None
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
        
        # Update learning rate based on validation loss
        scheduler.step(val_loss)
        
        epoch_time = time.time() - start_time
        
        logger.info(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
                   f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, High-Conf Acc: {train_high_conf_acc:.4f} ({train_high_conf_ratio*100:.1f}%) | "
                   f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, High-Conf Acc: {val_high_conf_acc:.4f} ({val_high_conf_ratio*100:.1f}%), F1: {val_f1:.4f} | "
                   f"Time: {epoch_time:.2f}s")
        
        # Early stopping check - now based on high confidence accuracy
        if val_high_conf_acc > best_high_conf_acc and val_high_conf_ratio >= 0.01:  # Changed from 0.1 to 0.01 (1%)
            best_high_conf_acc = val_high_conf_acc
            best_model = model.state_dict().copy()
            patience_counter = 0
            
            # Save best model
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_model_M1.pth')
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
                'feature_stds': feature_stds.to_dict() if hasattr(feature_stds, 'to_dict') else feature_stds
            }, save_path)
            
            logger.info(f"Best model saved with validation high-conf accuracy: {val_high_conf_acc:.4f} ({val_high_conf_ratio*100:.1f}% samples)")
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
               f"High-Conf Accuracy: {test_high_conf_acc:.4f} ({test_high_conf_ratio*100:.1f}% samples), "
               f"Precision: {test_precision:.4f}, Recall: {test_recall:.4f}, "
               f"F1: {test_f1:.4f}, AUC: {test_auc:.4f}")
    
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
