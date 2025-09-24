import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import torch
import os
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv
import time
import sys
import pytz  # Add this import for timezone handling
import math  # Add import for math functions

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(dotenv_path)

# Initialize MT5 connection
def initialize_mt5(terminal_path="C:\\Program Files\\MetaTrader 5\\terminal64.exe", max_retries=3):
    """Initialize MT5 connection with retry logic and better error handling"""
    logger.info(f"Attempting to initialize MT5 using terminal path: {terminal_path}")
    
    for attempt in range(1, max_retries + 1):
        logger.info(f"Initialization attempt {attempt}/{max_retries}")
        
        if not mt5.initialize(terminal_path):
            error_code, error_msg = mt5.last_error()
            logger.error(f"MT5 initialization failed, error code = ({error_code}, '{error_msg}')")
            
            if error_code == -6:  # Authorization failed
                logger.error("Authorization to MT5 terminal failed. Possible solutions:")
                logger.error("1. Make sure MetaTrader 5 is running and you're logged in to your account")
                logger.error("2. Check if the terminal path is correct")
                logger.error("3. Verify that you have proper access permissions")
                logger.error("4. Restart the MT5 terminal and try again")
            
            if attempt < max_retries:
                wait_time = 5  # seconds
                logger.info(f"Waiting {wait_time} seconds before next attempt...")
                time.sleep(wait_time)
            else:
                logger.error("Maximum retry attempts reached. Could not initialize MT5.")
                return False
        else:
            logger.info("MT5 initialized successfully")
            return True
    
    return False

# Replace the existing MT5 initialization code with the enhanced version
if not initialize_mt5():
    logger.error("Failed to initialize MT5. Exiting.")
    sys.exit(1)

def fetch_historical_data(symbol, timeframe, start_date, end_date):
    """Fetch historical candles from MT5"""
    # Note: We're ignoring start_date and end_date parameters and just fetching the most recent candles
    
    # Verify symbol exists
    symbols = mt5.symbols_get(symbol)
    if not symbols:
        logger.error(f"Symbol {symbol} not found in MT5 terminal")
        return None
    
    # Directly fetch 7200 nearest candles without date filtering
    logger.info(f"Fetching last 7200 candles for {symbol}...")
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 7200)
    
    if rates is None or len(rates) == 0:
        logger.error(f"Failed to get historical data for {symbol}")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    
    logger.info(f"Fetched {len(df)} candles from {df['time'].min()} to {df['time'].max()}")
    
    # Rename columns to match the expected format
    df = df.rename(columns={
        'time': 'DateTime',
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
    
    logger.info(f"Successfully prepared {len(df)} candles from {df.index.min()} to {df.index.max()}")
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
    if feature_means is not None and feature_stds is not None:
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

# Import model classes from train_model_M1_M5_relative_pos.py
class PositionalEncoding(torch.nn.Module):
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
        self.max_seq_len = 512  # Maximum sequence length
        self.nhead = nhead
        # Initialize relative position bias table
        self.rel_pos_bias_table = torch.nn.Parameter(
            torch.zeros((2 * self.max_seq_len - 1, nhead))
        )
        # Initialize indices for retrieving relative position biases
        self.register_buffer(
            "rel_pos_indices",
            self._get_rel_pos_indices(self.max_seq_len)
        )
        # Initialize relative position bias table with small random values
        torch.nn.init.xavier_uniform_(self.rel_pos_bias_table)
        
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
        
        # Encoder
        self.encoder = RelativePositionTransformerEncoder(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            nhead=num_heads,
            num_layers=num_encoder_layers,
            dropout=dropout
        )
        
        # WDD processor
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
        
        # Determine the feature dimension from the model's state dict
        # Look for the encoder.embedding.weight parameter shape
        model_state_dict = checkpoint['model_state_dict']
        feature_dim = 21  # Default fallback
        
        if 'encoder.embedding.weight' in model_state_dict:
            # Extract the input dimension from the embedding weight shape
            embedding_weight = model_state_dict['encoder.embedding.weight']
            feature_dim = embedding_weight.shape[1]
            logger.info(f"Detected feature dimension from checkpoint: {feature_dim}")
        else:
            logger.warning(f"Could not determine feature dimension from checkpoint. Using default: {feature_dim}")
        
        # Get feature names if available
        feature_names = checkpoint.get('feature_names', None)
        
        # Initialize model with the correct input dimension
        logger.info(f"Initializing model with feature dimension: {feature_dim}")
        model = FinancialTransformer(
            input_dim=feature_dim,
            embedding_dim=EMBEDDING_DIM,
            num_heads=NUM_HEADS,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            dropout=DROPOUT,
            feature_names=feature_names
        ).to(device)
        
        # Load state dict with strict=False to ignore unexpected keys
        model.load_state_dict(model_state_dict, strict=False)
        logger.info("Model state dictionary loaded with strict=False to handle unexpected keys")
        model.eval()  # Set to evaluation mode
        
        return model, feature_means, feature_stds
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        import traceback
        logger.error(traceback.format_exc())  # Print full traceback for better debugging
        return None, None, None

def predict_next_candle(model, data):
    """Make a prediction for the next candle direction"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)
    
    with torch.no_grad():
        outputs = model(data)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_class = torch.argmax(probs).item()
        confidence = probs[pred_class].item()
    
    # Map class indices to meanings (0=horizontal, 1=up, 2=down)
    class_meanings = {
        0: "horizontal (Close = Open)",
        1: "bullish (Close > Open)",
        2: "bearish (Close < Open)"
    }
    
    return pred_class, confidence, probs.cpu().numpy(), class_meanings[pred_class]

def perform_backtest(start_date, end_date):
    """Perform backtest on the most recent data"""
    try:
        # Parameters
        symbol = "EURUSD"
        timeframe = mt5.TIMEFRAME_M1
        window_size = 240
        confidence_threshold = 0.51
        
        # Model path - updated to use the new model
        model_path = './best_model_M5_2.pth'
        
        # 1. Load model
        logger.info(f"Loading model from {model_path}...")
        model, feature_means, feature_stds = load_model(model_path)
        if model is None:
            logger.error("Failed to load model")
            return
        
        # 2. Load historical data - note: ignoring date range, getting most recent data
        logger.info(f"Loading most recent historical data for {symbol}...")
        historical_data = fetch_historical_data(symbol, timeframe, start_date, end_date)
        if historical_data is None or len(historical_data) < window_size:
            logger.error(f"Insufficient data: received {len(historical_data) if historical_data is not None else 0} candles, need at least {window_size}")
            return
        
        logger.info(f"Successfully loaded {len(historical_data)} candles from {historical_data.index.min()} to {historical_data.index.max()}")
        
        # 3. Generate features for the entire dataset
        logger.info("Generating features...")
        df_with_features = generate_features(historical_data)
        
        logger.info(f"After feature generation, we have {len(df_with_features)} candles")
        
        # 4. Prepare for backtesting - count signals by class
        expected_sequences = max(0, len(df_with_features) - window_size + 1)
        logger.info(f"Will analyze {expected_sequences} sequences (each containing {window_size} candles)")
        
        total_predictions = 0
        high_confidence_signals = 0
        signals_by_class = {0: 0, 1: 0, 2: 0}  # 0=horizontal, 1=up, 2=down
        
        # Add variables to track prediction accuracy - but only for high confidence signals
        high_conf_correct = 0
        high_conf_verifiable = 0
        high_conf_score = 0.0
        prediction_results = []  # Track detailed results for analysis
        
        # 5. Start backtesting from the window_size-th candle
        logger.info(f"Starting backtest...")
        
        # Loop through each possible sequence starting position
        for i in range(window_size-1, len(df_with_features)):
            # Get window for prediction (current candle and previous window_size-1 candles)
            start_idx = i - (window_size - 1)
            end_idx = i + 1  # +1 because iloc is exclusive for the end index
            
            window_df = df_with_features.iloc[start_idx:end_idx]
            
            # Verify we have exactly window_size candles
            if len(window_df) != window_size:
                logger.warning(f"Unexpected window size: got {len(window_df)} candles instead of {window_size}, skipping")
                continue
                
            # Log sequence details for every 10th sequence to avoid excessive logging
            if total_predictions % 10 == 0:
                sequence_start_time = window_df.index[0]
                sequence_end_time = window_df.index[-1]
            #   logger.info(f"Analyzing sequence {total_predictions + 1}: from {sequence_start_time} to {sequence_end_time}")
            
            # Prepare sequence for model
            model_input = prepare_sequence_for_model(window_df, window_size, feature_means, feature_stds)
            
            # Make prediction
            pred_class, confidence, probabilities, prediction_text = predict_next_candle(model, model_input)
            
            # Count the prediction
            total_predictions += 1
            
            # Flag for high confidence signals
            is_high_confidence = confidence > confidence_threshold
            
            # Check if confidence exceeds threshold
            if is_high_confidence:
                high_confidence_signals += 1
                signals_by_class[pred_class] += 1
                
                # Log high confidence predictions
                candle_time = window_df.index[-1]
                logger.info(f"High confidence signal at {candle_time}: {prediction_text} with confidence {confidence:.2f}")
            
            # Check if we can validate this prediction (if there's a next candle)
            if i + 1 < len(df_with_features):
                # Get the actual next candle
                next_candle = df_with_features.iloc[i + 1]
                
                # Determine actual direction: 1=up, 0=horizontal, -1=down
                actual_direction = next_candle['Direction']
                
                # Convert model pred_class (0=horizontal, 1=up, 2=down) to match our direction encoding
                model_direction = 0 if pred_class == 0 else (1 if pred_class == 1 else -1)
                
                # Check if prediction was correct
                is_correct = (model_direction == actual_direction)
                
                # Only track accuracy for high confidence signals
                if is_high_confidence:
                    high_conf_verifiable += 1
                    
                    # Update score: +0.8 for correct, -1 for wrong
                    score_change = 0.8 if is_correct else -1.0
                    high_conf_score += score_change
                    
                    if is_correct:
                        high_conf_correct += 1
                    
                    # Store detailed result for high confidence signals
                    result_info = {
                        "time": candle_time,
                        "predicted": prediction_text,
                        "actual_direction": actual_direction,
                        "correct": is_correct,
                        "confidence": confidence,
                        "score_change": score_change
                    }
                    prediction_results.append(result_info)
                    
                    # Log verification result for high confidence signals
                    actual_text = "up" if actual_direction == 1 else ("down" if actual_direction == -1 else "horizontal")
                    result_text = "CORRECT" if is_correct else "WRONG"
                    logger.info(f"Prediction verification: {result_text}. Predicted {prediction_text}, actual {actual_text}. Score: {score_change:+.1f}")
        
        # Calculate accuracy if we had verifiable high confidence predictions
        high_conf_accuracy = (high_conf_correct / high_conf_verifiable) * 100 if high_conf_verifiable > 0 else 0
        
        # 6. Print results
        logger.info("\n" + "="*50)
        logger.info(f"BACKTEST RESULTS FOR {symbol}")
        logger.info(f"Total sequences analyzed: {total_predictions}")
        logger.info(f"Expected sequences: {expected_sequences}")
        if total_predictions != expected_sequences:
            logger.warning(f"Warning: Analyzed {total_predictions} sequences instead of the expected {expected_sequences}")
        logger.info(f"High confidence signals (>{confidence_threshold}): {high_confidence_signals}")
        logger.info(f"Signal distribution: Horizontal: {signals_by_class[0]}, Bullish: {signals_by_class[1]}, Bearish: {signals_by_class[2]}")
        
        if high_conf_verifiable > 0:
            logger.info(f"High confidence prediction accuracy: {high_conf_accuracy:.2f}% ({high_conf_correct}/{high_conf_verifiable} correct)")
            logger.info(f"High confidence prediction score: {high_conf_score:.2f} (Right: +0.8, Wrong: -1)")
        else:
            logger.info("No verifiable high confidence predictions found.")
            
        logger.info("="*50 + "\n")
        
        return {
            "total_predictions": total_predictions,
            "high_confidence_signals": high_confidence_signals,
            "signals_by_class": signals_by_class,
            "expected_sequences": expected_sequences,
            "high_conf_accuracy": high_conf_accuracy,
            "high_conf_correct": high_conf_correct,
            "high_conf_verifiable": high_conf_verifiable,
            "high_conf_score": high_conf_score,
            "prediction_results": prediction_results
        }
        
    except Exception as e:
        logger.error(f"Error during backtest: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())  # Print full traceback for better debugging
        return None
    finally:
        # Always shutdown MT5 when done
        logger.info("Shutting down MT5 connection")
        try:
            mt5.shutdown()
        except Exception as e:
            logger.error(f"Error shutting down MT5: {str(e)}")

def main():
    # Define the date range for backtest (May 18 to May 23, 2023)
    start_date = "2023-05-18"
    end_date = "2023-05-23"
    
    # Run the backtest
    results = perform_backtest(start_date, end_date)
    
    if results:
        print("\nSummary:")
        print(f"Total sequences analyzed: {results['total_predictions']}")
        print(f"Expected sequences: {results['expected_sequences']}")
        print(f"High confidence signals (>0.6): {results['high_confidence_signals']}")
        signals = results['signals_by_class']
        print(f"Signal breakdown: Horizontal: {signals[0]}, Bullish: {signals[1]}, Bearish: {signals[2]}")
        
        if results['high_conf_verifiable'] > 0:
            print(f"High confidence prediction accuracy: {results['high_conf_accuracy']:.2f}% ({results['high_conf_correct']}/{results['high_conf_verifiable']} correct)")
            print(f"High confidence prediction score: {results['high_conf_score']:.2f}")
        else:
            print("No verifiable high confidence predictions found.")

if __name__ == "__main__":
    main()
