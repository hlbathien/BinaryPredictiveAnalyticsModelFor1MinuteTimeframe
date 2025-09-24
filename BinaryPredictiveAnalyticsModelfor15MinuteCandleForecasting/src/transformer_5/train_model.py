import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore
import math

# Configuration
SEQ_LEN = 60  # Lookback period (number of M15 candles)
D_MODEL = 128  # Embedding dimension
NHEAD = 4      # Number of attention heads
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
DIM_FEEDFORWARD = 512 # Dimension of feedforward network
DROPOUT = 0.1
BATCH_SIZE = 32
EPOCHS = 10 # For demonstration; needs tuning
LEARNING_RATE = 0.001

# Define numerical and an initial list for binary features
NUMERICAL_FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'Spread', 'Volume_Ratio', 'Spread_Ratio',
    'RSI', 'MA50', 'MACD', 'MACD_Signal', 'Bollinger_Upper', 'Bollinger_Middle',
    'Bollinger_Lower', 'Stochastic_K', 'Stochastic_D', 'Daily_MA50', 'Daily_RSI', 'Daily_MACD'
]
BINARY_FEATURES = [] # Will be populated after derivation


# 1. Data Preprocessing and Input Representation
class TimeSeriesDataset(Dataset):
    def __init__(self, data_df, seq_len, numerical_cols, binary_cols):
        self.seq_len = seq_len
        self.numerical_cols = numerical_cols
        self.binary_cols = binary_cols
        
        self.processed_data, self.targets = self._preprocess_and_window(data_df.copy())

    def _preprocess_and_window(self, df):
        # Convert DateTime
        df['DateTime'] = pd.to_datetime(df['DateTime'])

        # Handle Missing Values (Forward Fill then Backward Fill)
        df.ffill(inplace=True)
        df.bfill(inplace=True)

        # Outlier Handling (Z-score capping at +/- 3 std dev for numerical features)
        for col in self.numerical_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce') # Ensure numeric
                df.dropna(subset=[col], inplace=True) # Drop rows if critical col becomes NaN
                zs = zscore(df[col])
                df[col] = np.where(zs > 3, df[col].mean() + 3*df[col].std(), df[col])
                df[col] = np.where(zs < -3, df[col].mean() - 3*df[col].std(), df[col])
            else:
                print(f"Warning: Numerical feature '{col}' not found in DataFrame during outlier handling.")


        # Temporal Feature Derivation
        df['hour'] = df['DateTime'].dt.hour
        df['day_of_week'] = df['DateTime'].dt.dayofweek # Monday=0, Sunday=6

        hour_dummies = pd.get_dummies(df['hour'], prefix='hour', dtype=int)
        # Sunday is 6. isFriday is day_of_week == 4.
        # isMonday, isTuesday, isWednesday, isThursday, isFriday, isSunday
        day_mapping = {0: 'isMonday', 1: 'isTuesday', 2: 'isWednesday', 3: 'isThursday', 4: 'isFriday', 5: 'isSaturday', 6: 'isSunday'}
        df['day_name'] = df['day_of_week'].map(day_mapping)
        day_dummies = pd.get_dummies(df['day_name'], dtype=int)
        
        # Ensure all specified day columns are present, fill with 0 if a day is not in data
        specified_days = ['isMonday', 'isTuesday', 'isWednesday', 'isThursday', 'isFriday', 'isSunday']
        for day_col in specified_days:
            if day_col not in day_dummies.columns:
                day_dummies[day_col] = 0
        day_dummies = day_dummies[specified_days] # Keep only specified days

        df = pd.concat([df, hour_dummies, day_dummies], axis=1)
        
        # Update global BINARY_FEATURES list
        global BINARY_FEATURES
        BINARY_FEATURES = list(hour_dummies.columns) + list(day_dummies.columns)
        
        all_feature_cols = self.numerical_cols + BINARY_FEATURES
        
        # Check if all features are present
        missing_cols = [col for col in all_feature_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns after preprocessing: {missing_cols}")

        # Normalization (Z-score) for numerical features
        scaler = StandardScaler()
        df[self.numerical_cols] = scaler.fit_transform(df[self.numerical_cols])

        # Define Target
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df.dropna(subset=['Target'], inplace=True) # Remove last row with NaN target

        # Windowing and Input Embeddings Construction (features concatenation)
        sequences = []
        targets = []
        
        feature_data = df[all_feature_cols].values
        target_data = df['Target'].values

        for i in range(len(df) - self.seq_len):
            sequences.append(feature_data[i:i + self.seq_len])
            targets.append(target_data[i + self.seq_len -1]) # Target corresponds to the end of the sequence

        return torch.FloatTensor(np.array(sequences)), torch.FloatTensor(np.array(targets)).unsqueeze(1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.processed_data[idx], self.targets[idx]

# 2. Transformer Architecture
class PositionalEncoding(nn.Module):
    # Adds positional information to input embeddings.
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) # Shape: (max_len, 1, d_model)
        self.register_buffer('pe', pe) # Not a model parameter

    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerBinaryClassifier(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout, seq_len):
        super(TransformerBinaryClassifier, self).__init__()
        self.d_model = d_model
        self.seq_len = seq_len

        # Input Embedding Layer: Projects concatenated features to d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=seq_len + 1) # +1 for decoder token

        # Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)

        # Decoder
        # For binary classification, decoder processes a single "start token" against encoder's memory.
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=False)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        
        # Decoder's input token (learned embedding)
        # This token acts as the query to the decoder to produce the classification output.
        self.decoder_input_token = nn.Parameter(torch.rand(1, 1, d_model)) # (seq_len=1, batch_size=1, d_model)

        # Output Layer
        # Takes the decoder's output for the token and maps it to a single logit.
        self.fc_out = nn.Linear(d_model, 1)
        
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.input_projection.weight.data.uniform_(-initrange, initrange)
        self.input_projection.bias.data.zero_()
        self.fc_out.weight.data.uniform_(-initrange, initrange)
        self.fc_out.bias.data.zero_()

    def forward(self, src):
        # src shape: (batch_size, seq_len, input_dim)
        
        # Project input features to d_model
        src = self.input_projection(src) * math.sqrt(self.d_model) # (batch_size, seq_len, d_model)
        src = src.transpose(0, 1) # (seq_len, batch_size, d_model) for Transformer
        src = self.pos_encoder(src)
        
        # Encoder
        memory = self.transformer_encoder(src) # (seq_len, batch_size, d_model)
        
        # Decoder
        # Prepare decoder input: repeat the learned token for each item in the batch
        batch_size = src.size(1)
        # tgt shape: (1, batch_size, d_model) - sequence length of 1 for classification
        tgt = self.decoder_input_token.repeat(1, batch_size, 1) 
        tgt = self.pos_encoder.dropout(self.pos_encoder.pe[:1, :] + tgt) # Add positional encoding to the token as well
                                                                        # Using pe[:1,:] as it's the first token for decoder.

        # Decoder output for the single token
        # memory_key_padding_mask can be added if needed for variable length sequences within batch
        output = self.transformer_decoder(tgt, memory) # (1, batch_size, d_model)
        
        # Final classification
        output = self.fc_out(output.squeeze(0)) # Squeeze to (batch_size, d_model) then (batch_size, 1)
        return output


# --- Main Execution ---
if __name__ == '__main__':
    # Load data
    try:
        df = pd.read_csv('data.csv')
    except FileNotFoundError:
        print("Error: data.csv not found. Please ensure the file exists or run the dummy data generation cell.")
        exit()

    # Create dataset and dataloaders
    # Note: BINARY_FEATURES is populated when TimeSeriesDataset is initialized for the first time.
    # Need to call it once to get the feature names correctly.
    # This is a bit of a workaround for dynamic feature creation.
    temp_dataset_for_feature_names = TimeSeriesDataset(df.head(), SEQ_LEN, NUMERICAL_FEATURES, BINARY_FEATURES)
    all_input_features_count = len(NUMERICAL_FEATURES) + len(BINARY_FEATURES)
    
    # Split data (simple split for demonstration)
    train_size = int(0.8 * len(df))
    train_df = df[:train_size]
    test_df = df[train_size:]

    train_dataset = TimeSeriesDataset(train_df, SEQ_LEN, NUMERICAL_FEATURES, BINARY_FEATURES)
    test_dataset = TimeSeriesDataset(test_df, SEQ_LEN, NUMERICAL_FEATURES, BINARY_FEATURES)
    
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print("Not enough data to create sequences with the current SEQ_LEN. Try a smaller SEQ_LEN or more data.")
        exit()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Number of numerical features: {len(NUMERICAL_FEATURES)}")
    print(f"Number of binary features: {len(BINARY_FEATURES)}")
    print(f"Total input features to model projection layer: {all_input_features_count}")

    # Initialize model, loss, optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = TransformerBinaryClassifier(
        input_dim=all_input_features_count,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        seq_len=SEQ_LEN
    ).to(device)

    criterion = nn.BCEWithLogitsLoss() # Numerically stable
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 5 == 0: # Print mini-batch loss
                 print(f"Epoch [{epoch+1}/{EPOCHS}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}], Average Training Loss: {avg_train_loss:.4f}")

        # Evaluation
        model.eval()
        total_eval_loss = 0
        correct_predictions = 0
        total_samples = 0
        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(device), targets.to(device)
                outputs = model(data)
                loss = criterion(outputs, targets)
                total_eval_loss += loss.item()
                
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                correct_predictions += (predicted == targets).sum().item()
                total_samples += targets.size(0)
        
        avg_eval_loss = total_eval_loss / len(test_loader)
        accuracy = correct_predictions / total_samples
        print(f"Epoch [{epoch+1}/{EPOCHS}], Validation Loss: {avg_eval_loss:.4f}, Accuracy: {accuracy:.4f}")

    print("Training finished.")

    # Example of making a prediction with a sample (if needed)
    # model.eval()
    # sample_data, _ = next(iter(test_loader))
    # sample_data = sample_data.to(device)
    # with torch.no_grad():
    #     prediction_logit = model(sample_data[:1]) # Predict for one sample
    #     prediction_prob = torch.sigmoid(prediction_logit)
    #     predicted_class = (prediction_prob > 0.5).item()
    # print(f"Sample prediction: Logit: {prediction_logit.item()}, Prob: {prediction_prob.item()}, Class: {predicted_class}")