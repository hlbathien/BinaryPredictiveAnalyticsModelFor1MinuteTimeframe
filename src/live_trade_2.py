import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import torch
import os
import logging
import time
import math
from datetime import datetime
from dotenv import load_dotenv
import sys

# Import our Discord bot module (fixing the import)
from discord_bot import start_discord_bot, send_discord_signal, update_discord_signal_result

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(dotenv_path)

if not mt5.initialize("C:\\Program Files\\MetaTrader 5\\terminal64.exe"):
    print("initialize() failed, error code =", mt5.last_error())
    quit()

# Track active signals
active_signals = {}  # {timestamp: {symbol, predicted_class, signal_id}}

def fetch_latest_data(symbol, timeframe, num_candles):
    """Fetch the latest candles from MT5"""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_candles)
    if rates is None:
        logger.error(f"Failed to get historical data for {symbol}")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(rates)
    
    # Convert time to datetime
    df['DateTime'] = pd.to_datetime(df['time'], unit='s')
    
    # Rename columns to match the expected format
    df = df.rename(columns={
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'close': 'Close',
        'tick_volume': 'Volume'
    })
    
    # Set DateTime as index
    df.set_index('DateTime', inplace=True)
    
    # Remove unnecessary columns
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    return df

def generate_features(df):
    """Generate features from OHLC data including technical indicators"""
    # Basic features
    # Size = absolute difference between close and open
    df['Size'] = abs(df['Close'] - df['Open'])
    
    # Direction: 1 = up, 0 = return (close = open), -1 = down
    df['Direction'] = 0
    df.loc[df['Close'] > df['Open'], 'Direction'] = 1
    df.loc[df['Close'] < df['Open'], 'Direction'] = -1
    
    # Calculate wicks
    df['Top_wick'] = df['High'] - df[['Open', 'Close']].max(axis=1)
    df['Bottom_wick'] = df[['Open', 'Close']].min(axis=1) - df['Low']
    
    # Calculate Wick feature
    df['Wick'] = df['Top_wick'] + df['Bottom_wick']
    
    # Create Wick to Size Ratio
    if df['Size'].min() > 0:
        df['Wick_to_Size_Ratio'] = df['Wick'] / df['Size']
        # Replace infinity and NaN values with 0
        df['Wick_to_Size_Ratio'].replace([np.inf, -np.inf, np.nan], 0, inplace=True)
    else:
        df['Wick_to_Size_Ratio'] = 0
    
    # Calculate CCWSD: Consecutive Candle With Same Direction
    df['CCWSD'] = (df['Direction'] != df['Direction'].shift()).cumsum()
    df['CCWSD'] = df.groupby('CCWSD').cumcount() + 1
    
    # Add technical indicators
    # EMA
    df['EMA_7'] = df['Close'].ewm(span=7, adjust=False).mean()
    df['EMA_14'] = df['Close'].ewm(span=14, adjust=False).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=4).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=4).mean()
    rs = gain / loss.replace(0, np.nan).fillna(gain)
    df['RSI_4'] = 100 - (100 / (1 + rs))
    
    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD_Line'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD_Line'].ewm(span=9, adjust=False).mean()
    df['MACD_Histogram'] = df['MACD_Line'] - df['MACD_Signal']
    
    # Bollinger Bands
    df['BB_Mid'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_High'] = df['BB_Mid'] + 2 * bb_std
    df['BB_Low'] = df['BB_Mid'] - 2 * bb_std
    
    # OBV (On-Balance Volume)
    df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
    df['OBV_MA_20'] = df['OBV'].rolling(window=20).mean()
    
    # ADX
    plus_dm = df['High'].diff()
    minus_dm = df['Low'].diff(-1).abs()
    plus_dm = plus_dm.where(plus_dm > 0, 0)
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where(minus_dm > 0, 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    
    tr1 = df['High'] - df['Low']
    tr2 = (df['High'] - df['Close'].shift()).abs()
    tr3 = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    atr = tr.rolling(window=14).mean()
    plus_di = 100 * (plus_dm.rolling(window=14).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(window=14).mean() / atr)
    
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    df['ADX_14'] = dx.rolling(window=14).mean()
    df['ADX_Pos'] = plus_di
    df['ADX_Neg'] = minus_di
    
    # CCI
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    sma_tp = typical_price.rolling(window=7).mean()
    mad = typical_price.rolling(window=7).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    df['CCI_7'] = (typical_price - sma_tp) / (0.015 * mad)
    
    # Drop NaN values that might have been created
    df = df.dropna()
    
    return df

def prepare_sequence_for_model(df, window_size, feature_means=None, feature_stds=None):
    """Prepare the sequence data for model inference"""
    # Define feature groups based on the new model's expectations
    numerical_features = [
        'Open', 'High', 'Low', 'Close', 'EMA_7', 'EMA_14', 'RSI_4', 'MACD_Line', 
        'MACD_Signal', 'MACD_Histogram', 'BB_High', 'BB_Mid', 'BB_Low', 'OBV', 
        'OBV_MA_20', 'ADX_14', 'ADX_Pos', 'ADX_Neg', 'CCI_7'
    ]
    categorical_features = ['Direction']
    derived_features = []
    
    # Use only available features (that exist in the dataframe)
    numerical_features = [col for col in numerical_features if col in df.columns]
    categorical_features = [col for col in categorical_features if col in df.columns]
    
    # All features to use
    features = numerical_features + categorical_features + derived_features
    
    # Extract the window
    window = df.iloc[-window_size:].copy()
    
    # Calculate window metrics
    window_range = window['High'].max() - window['Low'].min()
    
    # Calculate Window Direction Dominance (WDD)
    direction_counts = window['Direction'].value_counts()
    up_candles = direction_counts.get(1, 0)
    neutral_candles = direction_counts.get(0, 0)
    total_non_neutral = window_size - neutral_candles
    wdd = up_candles / total_non_neutral if total_non_neutral > 0 else 0.5
    
    # Get base features
    base_features = window[features].values
    
    # Create features array with window metrics
    feature_dim = len(features) + 2  # +2 for window_range and wdd
    window_with_metrics = np.zeros((window_size, feature_dim), dtype=np.float32)
    window_with_metrics[:, :len(features)] = base_features
    window_with_metrics[:, len(features)] = window_range
    window_with_metrics[:, len(features)+1] = wdd
    
    # Apply standardization if means and stds are provided for numerical features
    if feature_means is not None and feature_stds are not None:
        logger.info("Applying feature standardization for inference")
        
        # Get the positions of numerical features in the feature list
        for i, feature in enumerate(features):
            if feature in numerical_features and feature in feature_means and feature in feature_stds:
                # Get mean and std for this feature
                mean = feature_means[feature]
                std = max(feature_stds[feature], 1e-6)  # Avoid division by zero
                
                # Apply standardization
                window_with_metrics[:, i] = (window_with_metrics[:, i] - mean) / std
    
    # Convert to tensor with batch dimension
    return torch.tensor(window_with_metrics, dtype=torch.float32).unsqueeze(0)

class PositionalEncoding(torch.nn.Module):
    """Positional encoding for the transformer model"""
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

class RelativePositionTransformerEncoderLayer(torch.nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, batch_first=True):
        super(RelativePositionTransformerEncoderLayer, self).__init__()
        self.self_attn = torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        # Implementation of Feedforward model
        self.linear1 = torch.nn.Linear(d_model, dim_feedforward)
        self.dropout = torch.nn.Dropout(dropout)
        self.linear2 = torch.nn.Linear(dim_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.dropout1 = torch.nn.Dropout(dropout)
        self.dropout2 = torch.nn.Dropout(dropout)
        self.activation = torch.nn.ReLU()
        
        # Create relative position bias table and indices
        self.max_seq_len = 512
        self.nhead = nhead
        self.rel_pos_bias_table = torch.nn.Parameter(
            torch.zeros((2 * self.max_seq_len - 1, nhead))
        )
        self.register_buffer(
            "rel_pos_indices",
            self._get_rel_pos_indices(self.max_seq_len)
        )
        torch.nn.init.xavier_uniform_(self.rel_pos_bias_table)
        
    def _get_rel_pos_indices(self, seq_len):
        pos_indices = torch.arange(seq_len, device='cpu').unsqueeze(1).expand(-1, seq_len)
        rel_pos = pos_indices - pos_indices.transpose(0, 1)
        rel_pos += (self.max_seq_len - 1)
        return rel_pos
    
    def get_rel_pos_bias(self, seq_len):
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length ({seq_len}) exceeds maximum length ({self.max_seq_len})")
        rel_pos_indices = self.rel_pos_indices[:seq_len, :seq_len]
        rel_pos_bias = self.rel_pos_bias_table[rel_pos_indices.reshape(-1)]
        rel_pos_bias = rel_pos_bias.reshape(seq_len, seq_len, -1)
        rel_pos_bias = rel_pos_bias.permute(2, 0, 1)
        return rel_pos_bias
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        seq_len = src.size(1)
        rel_pos_bias = self.get_rel_pos_bias(seq_len)
        
        if src_mask is None:
            attn_mask = torch.zeros(seq_len, seq_len, dtype=src.dtype, device=src.device)
        else:
            attn_mask = src_mask
            
        src2, _ = self.self_attn(src, src, src, 
                                attn_mask=attn_mask, 
                                key_padding_mask=src_key_padding_mask,
                                need_weights=False)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class RelativePositionTransformerEncoder(torch.nn.Module):
    def __init__(self, input_dim, embedding_dim, nhead, num_layers, dropout=0.1):
        super(RelativePositionTransformerEncoder, self).__init__()
        self.embedding = torch.nn.Linear(input_dim, embedding_dim)
        self.layers = torch.nn.ModuleList([
            RelativePositionTransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=nhead,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_layers)
        ])
        self.norm = torch.nn.LayerNorm(embedding_dim)
        
    def forward(self, src, mask=None, src_key_padding_mask=None):
        output = self.embedding(src)
        for layer in self.layers:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        output = self.norm(output)
        return output

class TransformerEncoder(torch.nn.Module):
    def __init__(self, input_dim, embedding_dim, nhead, num_layers, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.embedding = torch.nn.Linear(input_dim, embedding_dim)
        self.pos_encoder = PositionalEncoding(embedding_dim)
        encoder_layers = torch.nn.TransformerEncoderLayer(
            d_model=embedding_dim, 
            nhead=nhead, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
    def forward(self, src):
        src = self.embedding(src)
        src = self.pos_encoder(src)
        return self.transformer_encoder(src)

class FeatureBiasedAttention(torch.nn.Module):
    def __init__(self, feature_names, feature_group_bias):
        super(FeatureBiasedAttention, self).__init__()
        self.feature_biases = torch.ones(len(feature_names))
        for i, feature in enumerate(feature_names):
            if feature in feature_group_bias:
                self.feature_biases[i] = feature_group_bias[feature]
        
        self.register_buffer('bias_factors', self.feature_biases)
        
    def forward(self, x):
        bias_expanded = self.bias_factors.view(1, 1, -1).expand(x.size(0), x.size(1), -1)
        return x * bias_expanded

class FinancialTransformer(torch.nn.Module):
    def __init__(self, input_dim, embedding_dim, num_heads, num_encoder_layers, dropout, feature_names=None):
        super(FinancialTransformer, self).__init__()
        
        # Feature biasing
        self.feature_biasing = None
        if feature_names and len(feature_names) > 0:
            # Define bias factors
            PRICE_BIAS = 1.0
            TREND_BIAS = 1.5
            OSCILLATOR_BIAS = 1.2
            VOLATILITY_BIAS = 1.3
            VOLUME_BIAS = 0.8
            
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
        self.wdd_processor = torch.nn.Sequential(
            torch.nn.Linear(1, embedding_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(embedding_dim // 2, embedding_dim),
            torch.nn.Tanh()
        )
        
        # Classifier
        self.feature_combiner = torch.nn.Linear(embedding_dim * 2, embedding_dim)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, embedding_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(embedding_dim // 2, 3)  # 3-class classification
        )
        
    def forward(self, x):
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
        
        # Extract WDD feature
        base_feature_count = x.shape[2] - 2
        wdd_values = x[:, -1, base_feature_count + 1].unsqueeze(1)  # Extract WDD values
        
        # Process the sequence through the transformer
        encoded = self.encoder(x)
        seq_features = encoded[:, -1, :]
        
        # Process WDD separately
        wdd_features = self.wdd_processor(wdd_values)
        
        # Combine sequence features with WDD features
        combined_features = torch.cat([seq_features, wdd_features], dim=1)
        combined_features = self.feature_combiner(combined_features)
        
        # Apply classifier
        return self.classifier(combined_features)

def load_model(model_path):
    """Load the trained model with the new architecture"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Extract feature standardization parameters if available
        feature_means = None
        feature_stds = None
        
        if 'feature_means' in checkpoint:
            feature_means = checkpoint['feature_means']
            logger.info("Successfully loaded feature means from checkpoint")
        else:
            logger.warning("Feature means not found in checkpoint, standardization will be skipped")
            
        if 'feature_stds' in checkpoint:
            feature_stds = checkpoint['feature_stds']
            logger.info("Successfully loaded feature standard deviations from checkpoint")
        else:
            logger.warning("Feature standard deviations not found in checkpoint, standardization will be skipped")
        
        # Hyperparameters (must match train_model_M1_M5_relative_pos.py)
        EMBEDDING_DIM = 128
        NUM_HEADS = 8
        NUM_ENCODER_LAYERS = 4
        DROPOUT = 0.1
        
        # Initialize model with the correct input dimension
        feature_dim = checkpoint.get('feature_dim', 21)  # Updated default based on new feature count
        
        # Get feature names if available
        feature_names = checkpoint.get('feature_names', None)
        
        # Initialize model
        model = FinancialTransformer(
            input_dim=feature_dim,
            embedding_dim=EMBEDDING_DIM,
            num_heads=NUM_HEADS,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            dropout=DROPOUT,
            feature_names=feature_names
        ).to(device)
        
        # Load state
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()  # Set to evaluation mode
        
        return model, feature_means, feature_stds
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None, None, None

def predict_next_candle(model, data):
    """Make a prediction for the next candle direction"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)
    
    # Debug standardization - add these lines to verify data is properly normalized
    input_mean = data.mean().item()
    input_std = data.std().item()
    # logger.info(f"Model input stats - Mean: {input_mean:.4f}, Std: {input_std:.4f}")
    
    # If mean is far from 0 and std is far from 1, data likely isn't properly standardized
    if abs(input_mean) > 0.5 or abs(input_std - 1.0) > 0.5:
        logger.warning("WARNING: Input data may not be properly standardized!")
    
    with torch.no_grad():
        outputs = model(data)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_class = torch.argmax(probs).item()
        confidence = probs[pred_class].item()
    
    # Debug raw model outputs before softmax
    # logger.info(f"Raw model outputs: {outputs[0].cpu().numpy()}")
    
    # Map class indices to meanings (0=horizontal, 1=up, 2=down)
    class_meanings = {
        0: "horizontal (Close = Open)",
        1: "bullish (Close > Open)",
        2: "bearish (Close < Open)"
    }
    
    return pred_class, confidence, probs.cpu().numpy(), class_meanings[pred_class]

def check_signal_outcomes(symbol, timeframe):
    """
    Check the outcomes of active signals by comparing predicted vs. actual candle direction
    """
    global active_signals
    
    if not active_signals:
        return
    
    logger.info(f"Checking outcomes for {len(active_signals)} active signals")
    
    # Get timestamps of signals that need checking
    signal_timestamps = list(active_signals.keys())
    
    for timestamp_str in signal_timestamps:
        try:
            # Parse the timestamp string to datetime
            signal_time = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
            
            # The candle we want to check is the one that started at the signal time
            # For a 1-minute timeframe, the candle would end 1 minute after signal_time
            
            # Get that specific candle from MT5
            from_time = signal_time
            rates = mt5.copy_rates_from(symbol, timeframe, from_time, 1)
            
            if rates is None or len(rates) == 0:
                logger.warning(f"Could not get candle data for signal at {timestamp_str}, will retry later")
                continue
            
            # Get the actual candle data
            candle = rates[0]
            actual_direction = "horizontal (Close = Open)"
            if candle['close'] > candle['open']:
                actual_direction = "bullish (Close > Open)"
            elif candle['close'] < candle['open']:
                actual_direction = "bearish (Close < Open)"
            
            # Get the signal details
            signal_info = active_signals[timestamp_str]
            predicted_class = signal_info['predicted_class']
            signal_id = signal_info['signal_id']
            
            # Determine if the prediction was correct
            is_correct = False
            if predicted_class == 0 and 'horizontal' in actual_direction:  # Horizontal
                is_correct = True
            elif predicted_class == 1 and 'bullish' in actual_direction:   # Bullish
                is_correct = True
            elif predicted_class == 2 and 'bearish' in actual_direction:   # Bearish
                is_correct = True
            
            result = "WIN" if is_correct else "LOSS"
            
            # Update the Discord message with the result
            logger.info(f"Updating signal {signal_id} with result: Predicted={signal_info['predicted_direction']}, Actual={actual_direction}, Result={result}")
            update_success = update_discord_signal_result(signal_id, actual_direction, result)
            
            if update_success:
                logger.info(f"Successfully updated signal {signal_id} with result {result}")
                # Remove the signal from active tracking
                del active_signals[timestamp_str]
            else:
                logger.error(f"Failed to update signal {signal_id}")
            
        except Exception as e:
            logger.error(f"Error checking outcome for signal at {timestamp_str}: {str(e)}")

def main():
    try:
        # Parameters
        symbol = "EURUSD"
        timeframe = mt5.TIMEFRAME_M1
        window_size = 240  # Same as in train_model_optimized.py
        
        # Model path - update to use the new model
        model_path = './best_model_M5.pth'
        
        # 1. Start Discord bot
        logger.info("Starting Discord bot...")
        discord_thread = start_discord_bot()
        
        # 2. Load model (only once at startup)
        logger.info(f"Loading model from {model_path}...")
        model, feature_means, feature_stds = load_model(model_path)
        if model is None:
            logger.error("Failed to load model")
            return
        
        # If standardization parameters are missing, display warning
        if feature_means is None or feature_stds is None:
            logger.warning("Standardization parameters not available - model may not produce reliable predictions")
        
        # Main loop for continuous predictions
        logger.info("Starting continuous prediction loop...")
        
        while True:
            try:
                current_time = datetime.now()
                
                # First check outcomes of active signals
                check_signal_outcomes(symbol, timeframe)
                
                # Wait until :50 seconds of current minute
                seconds_to_wait = 0
                
                # Calculate seconds to wait until next :50 mark
                if current_time.second < 50:
                    seconds_to_wait = 50 - current_time.second
                else:
                    seconds_to_wait = 60 - current_time.second + 50
                
                logger.info(f"Waiting {seconds_to_wait} seconds until next prediction at :50 second mark...")
                time.sleep(seconds_to_wait)
                
                # 2. Fetch data
                logger.info(f"Fetching {window_size} latest {symbol} M1 candles...")
                df = fetch_latest_data(symbol, timeframe, window_size)
                if df is None or len(df) < window_size:
                    logger.error(f"Insufficient data: received {len(df) if df is not None else 0} candles, need {window_size}")
                    continue  # Try again in the next iteration
                
                # 3. Generate features
                logger.info("Generating features...")
                df = generate_features(df)
                
                # 4. Prepare data for model
                logger.info("Preparing sequence for model...")
                model_input = prepare_sequence_for_model(df, window_size, feature_means, feature_stds)
                
                # 5. Make prediction
                logger.info("Making prediction...")
                pred_class, confidence, probabilities, prediction_text = predict_next_candle(model, model_input)
                
                # 6. Output results
                logger.info("\n" + "="*50)
                logger.info(f"PREDICTION FOR {symbol} NEXT CANDLE")
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                logger.info(f"Timestamp: {timestamp}")
                logger.info(f"Direction: {prediction_text}")
                logger.info(f"Confidence: {confidence:.2f}")
                logger.info(f"Class probabilities: Horizontal: {probabilities[0]:.2f}, Up: {probabilities[1]:.2f}, Down: {probabilities[2]:.2f}")
                logger.info("="*50 + "\n")
                
                # 7. Send to Discord if confidence > 0.6 (instead of making a sound)
                if confidence > 0.6:
                    logger.info("High confidence prediction detected! Sending to Discord...")
                    success, signal_id = send_discord_signal(
                        symbol=symbol,
                        direction=prediction_text,
                        confidence=confidence,
                        probabilities=probabilities,
                        timestamp=timestamp
                    )
                    if success:
                        logger.info(f"Successfully sent signal to Discord with ID {signal_id}")
                        # Track this signal for outcome checking
                        active_signals[timestamp] = {
                            'symbol': symbol,
                            'predicted_class': pred_class,
                            'predicted_direction': prediction_text,
                            'signal_id': signal_id
                        }
                    else:
                        logger.error("Failed to send signal to Discord")
                    
            except Exception as e:
                logger.error(f"Error in prediction cycle: {str(e)}")
                # Wait a bit before trying again
                time.sleep(10)
                
    except KeyboardInterrupt:
        logger.info("Prediction loop stopped by user")
    except Exception as e:
        logger.error(f"Error in main function: {str(e)}")
    finally:
        # Always shutdown MT5 when done
        logger.info("Shutting down MT5 connection")
        mt5.shutdown()

if __name__ == "__main__":
    main()
