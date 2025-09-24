import pandas as pd
import numpy as np
import argparse
from ta.trend import EMAIndicator, MACD, ADXIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator

def generate_features(df):
    """
    Generate technical indicators for 1-minute timeframe analysis
    
    Parameters:
    df (pandas.DataFrame): DataFrame with OHLC data
    
    Returns:
    pandas.DataFrame: DataFrame with added technical indicators
    """
    # 1. Exponential Moving Average (EMA)
    ema_fast = EMAIndicator(close=df['Close'], window=7, fillna=True)
    ema_slow = EMAIndicator(close=df['Close'], window=14, fillna=True)
    
    df['EMA_7'] = ema_fast.ema_indicator()
    df['EMA_14'] = ema_slow.ema_indicator()
    
    # 2. Relative Strength Index (RSI)
    rsi = RSIIndicator(close=df['Close'], window=4, fillna=True)
    df['RSI_4'] = rsi.rsi()
    
    # 3. Moving Average Convergence Divergence (MACD)
    macd = MACD(close=df['Close'], window_fast=5, window_slow=13, window_sign=6, fillna=True)
    df['MACD_Line'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Histogram'] = macd.macd_diff()
    
    # 4. Bollinger Bands
    bollinger = BollingerBands(close=df['Close'], window=20, window_dev=3, fillna=True)
    df['BB_High'] = bollinger.bollinger_hband()
    df['BB_Mid'] = bollinger.bollinger_mavg()
    df['BB_Low'] = bollinger.bollinger_lband()
    
    # 5. On-Balance Volume (OBV)
    obv = OnBalanceVolumeIndicator(close=df['Close'], volume=df['Volume'], fillna=True)
    df['OBV'] = obv.on_balance_volume()
    # OBV Moving Average
    df['OBV_MA_20'] = df['OBV'].rolling(window=20).mean()
    
    # 6. Average Directional Index (ADX)
    adx = ADXIndicator(high=df['High'], low=df['Low'], close=df['Close'], window=14, fillna=True)
    df['ADX_14'] = adx.adx()
    df['ADX_Pos'] = adx.adx_pos()
    df['ADX_Neg'] = adx.adx_neg()
    
    # 7. Commodity Channel Index (CCI)
    def calculate_cci(df, n=7):
        """Calculate Commodity Channel Index"""
        tp = (df['High'] + df['Low'] + df['Close']) / 3
        ma = tp.rolling(window=n).mean()
        md = tp.rolling(window=n).apply(lambda x: np.mean(np.abs(x - np.mean(x))))
        cci = (tp - ma) / (0.015 * md)
        return cci
    
    df['CCI_7'] = calculate_cci(df, 7)
    
    # Drop NaN values that might have been created by the calculations
    df = df.dropna()
    
    return df

def load_data(file_path):
    """
    Load financial data from CSV file and convert datetime
    
    Parameters:
    file_path (str): Path to the input CSV file
    
    Returns:
    pandas.DataFrame: Loaded DataFrame with datetime index
    """
    df = pd.read_csv(file_path)
    # Convert datetime format (assuming format like: 20000530 172700)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df.set_index('DateTime', inplace=True)
    
    return df

def save_data(df, output_path):
    """
    Save the processed DataFrame to a CSV file
    
    Parameters:
    df (pandas.DataFrame): DataFrame to save
    output_path (str): Path where to save the CSV file
    """
    # Reset index to make DateTime a column again before saving
    df_to_save = df.reset_index()
    
    # Ensure proper float formatting by explicitly converting numeric columns
    float_cols = df_to_save.select_dtypes(include=['float']).columns
    for col in float_cols:
        df_to_save[col] = df_to_save[col].astype(float)
    
    # Save with float_format parameter to control decimal precision
    df_to_save.to_csv(output_path, index=False, float_format='%.6f')
    print(f"Processed data saved to {output_path}")

def main():
    """
    Main function to process the data
    """
    # Hardcoded file paths
    input_path = "../data/processed/EURUSD1_clean.csv"
    output_path = "../data/processed/data_M1_technical.csv"
    
    print(f"Loading data from {input_path}...")
    df = load_data(input_path)
    
    print("Generating technical indicators...")
    df_processed = generate_features(df)
    
    # Count how many new features were added
    original_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    new_features_count = len(df_processed.columns) - len(original_cols)
    
    print(f"Generated {new_features_count} technical indicators")
    print(f"Dropped {len(df) - len(df_processed)} rows with NaN values")
    
    save_data(df_processed, output_path)
    
    # Display a sample of the processed data
    print("\nSample of processed data:")
    print(df_processed.head())

if __name__ == "__main__":
    main()
