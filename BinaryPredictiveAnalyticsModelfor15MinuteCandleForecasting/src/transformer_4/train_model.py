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
WINDOW_SIZE = 32  # 60 previous M15 candles (15 hours)
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
NUM_EPOCHS = 100
EMBEDDING_DIM = 128
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 4
DROPOUT = 0.1
EARLY_STOPPING_PATIENCE = 50

# Feature groups
NUMERICAL_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Volume'
]
HOUR_FEATURES = [f'hour_{i}' for i in range(24)]
DAY_FEATURES = ['isMonday', 'isTuesday', 'isWednesday', 'isThursday', 'isFriday', 'isSunday']
BINARY_FEATURES = HOUR_FEATURES + DAY_FEATURES

class FinancialDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)
        
    def __len__(self):
        return len(self.targets)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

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
            nn.Linear(embedding_dim // 2, 2)  # Binary classification
        )
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, features]
        encoded = self.encoder(x)
        # Use the representation of the last token for classification
        out = encoded[:, -1, :]
        return self.classifier(out)

def load_and_preprocess_data(file_path):
    """Load and preprocess the financial data"""
    logger.info(f"Loading data from {file_path}")
    
    # Load data
    df = pd.read_csv(file_path, parse_dates=['DateTime'])
    
    # Handle missing values
    df[NUMERICAL_FEATURES] = df[NUMERICAL_FEATURES].fillna(method='ffill').fillna(method='bfill')
    
    # Handle outliers using Winsorization
    for col in NUMERICAL_FEATURES:
        mean = df[col].mean()
        std = df[col].std()
        df[col] = df[col].clip(lower=mean - 3*std, upper=mean + 3*std)
    
    # Create target variable
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna(subset=['Target'])
    
    # Train-validation-test split (70-15-15)
    train_size = int(0.8 * len(df))
    val_size = int(0.1 * len(df))
    
    df_train = df.iloc[:train_size]
    df_val = df.iloc[train_size:train_size+val_size]
    df_test = df.iloc[train_size+val_size:]
    
    # Normalize features
    scaler = StandardScaler()
    df_train[NUMERICAL_FEATURES] = scaler.fit_transform(df_train[NUMERICAL_FEATURES])
    df_val[NUMERICAL_FEATURES] = scaler.transform(df_val[NUMERICAL_FEATURES])
    df_test[NUMERICAL_FEATURES] = scaler.transform(df_test[NUMERICAL_FEATURES])
    
    return df_train, df_val, df_test

def create_sequences(df, window_size):
    """Create sequences for the model input"""
    X, y = [], []
    features = NUMERICAL_FEATURES + BINARY_FEATURES
    
    for i in range(len(df) - window_size):
        X.append(df.iloc[i:i+window_size][features].values)
        y.append(df.iloc[i+window_size]['Target'])
    
    return np.array(X), np.array(y)

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_probs = []
    high_conf_preds = []
    high_conf_targets = []
    
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate probabilities and get predictions
        probs = torch.softmax(output, dim=1)[:, 1]
        preds = output.argmax(dim=1)
        
        # Store all predictions and targets for metrics
        all_probs.extend(probs.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(target.detach().cpu().numpy())
        
        # Store high confidence predictions and targets
        high_conf_mask = probs >= 0.55
        high_conf_preds.extend(preds[high_conf_mask].detach().cpu().numpy())
        high_conf_targets.extend(target[high_conf_mask].detach().cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics for all predictions
    accuracy = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    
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
    
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            
            # Calculate probabilities and get predictions
            probs = torch.softmax(output, dim=1)[:, 1]
            preds = output.argmax(dim=1)
            
            # Store all predictions and targets for metrics
            all_probs.extend(probs.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(target.detach().cpu().numpy())
            
            # Store high confidence predictions and targets
            high_conf_mask = probs >= 0.55
            high_conf_preds.extend(preds[high_conf_mask].detach().cpu().numpy())
            high_conf_targets.extend(target[high_conf_mask].detach().cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate standard metrics
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds)
    recall = recall_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    auc = roc_auc_score(all_targets, all_probs)
    
    # Calculate high confidence metrics
    high_conf_accuracy = accuracy_score(high_conf_targets, high_conf_preds) if len(high_conf_targets) > 0 else 0
    high_conf_ratio = len(high_conf_targets)/len(all_targets) if len(all_targets) > 0 else 0
    
    return avg_loss, accuracy, precision, recall, f1, auc, high_conf_accuracy, high_conf_ratio

def train_model():
    """Main function to train the model"""
    # Load and preprocess data
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'data.csv')
    df_train, df_val, df_test = load_and_preprocess_data(data_path)
    
    # Create sequences
    X_train, y_train = create_sequences(df_train, WINDOW_SIZE)
    X_val, y_val = create_sequences(df_val, WINDOW_SIZE)
    X_test, y_test = create_sequences(df_test, WINDOW_SIZE)
    
    logger.info(f"Training set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")
    
    # Create datasets and dataloaders
    train_dataset = FinancialDataset(X_train, y_train)
    val_dataset = FinancialDataset(X_val, y_val)
    test_dataset = FinancialDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    input_dim = len(NUMERICAL_FEATURES) + len(BINARY_FEATURES)
    model = FinancialTransformer(
        input_dim=input_dim,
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
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict().copy()
            patience_counter = 0
            
            # Save best model
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': best_model,
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'val_f1': val_f1
            }, save_path)
            
            logger.info(f"Best model saved with validation loss: {val_loss:.4f}")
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
