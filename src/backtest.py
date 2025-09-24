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
    """Generate basic features from OHLC data"""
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
    
    # Drop NaN values that might have been created
    df = df.dropna()
    
    return df

def prepare_sequence_for_model(df, window_size, feature_means=None, feature_stds=None):
    """Prepare the sequence data for model inference"""
    # Define feature groups
    numerical_features = ['Open', 'High', 'Low', 'Close', 'Size', 'Top_wick', 'Bottom_wick']
    categorical_features = ['Direction']
    derived_features = ['CCWSD', 'Wick', 'Wick_to_Size_Ratio']
    
    # All features to use - those that exist in the dataframe
    features = [col for col in numerical_features + categorical_features + derived_features if col in df.columns]
    
    # Extract the window
    window = df.iloc[-window_size:].copy()
    
    # Calculate window metrics
    median_size = window['Size'].median()
    median_wick = window['Wick'].median()
    
    # Calculate Window Direction Dominance (WDD)
    direction_counts = window['Direction'].value_counts()
    up_candles = direction_counts.get(1, 0)
    neutral_candles = direction_counts.get(0, 0)
    total_non_neutral = window_size - neutral_candles
    wdd = up_candles / total_non_neutral if total_non_neutral > 0 else 0.5
    
    # Get base features
    base_features = window[features].values
    
    # Create features array with window metrics
    feature_dim = len(features) + 3  # +3 for median_size, median_wick, wdd
    window_with_metrics = np.zeros((window_size, feature_dim), dtype=np.float32)
    window_with_metrics[:, :len(features)] = base_features
    window_with_metrics[:, len(features)] = median_size
    window_with_metrics[:, len(features)+1] = median_wick
    window_with_metrics[:, len(features)+2] = wdd
    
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

# Import the model-related classes from live_trade.py
from live_trade import PositionalEncoding, TransformerEncoder, FinancialTransformer, load_model, predict_next_candle

def perform_backtest(start_date, end_date):
    """Perform backtest on the most recent data"""
    try:
        # Parameters
        symbol = "EURUSD"
        timeframe = mt5.TIMEFRAME_M1
        window_size = 240
        confidence_threshold = 0.51
        
        # Model path
        model_path = './best_model_M5.pth'
        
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
