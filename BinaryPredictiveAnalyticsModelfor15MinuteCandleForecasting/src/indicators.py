import pandas as pd
import numpy as np

def calculate_rsi(series, period=14):
    """Calculate Relative Strength Index (RSI)"""
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    
    # Handle division by zero
    rs = avg_gain / avg_loss.replace(0, np.finfo(float).eps)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

def calculate_sma(series, period):
    """Calculate Simple Moving Average (SMA)"""
    return series.rolling(window=period).mean()

def calculate_macd(series, fast_period=12, slow_period=26, signal_period=9):
    """Calculate MACD, Signal line, and Histogram"""
    # Calculate EMAs
    ema_fast = series.ewm(span=fast_period, adjust=False).mean()
    ema_slow = series.ewm(span=slow_period, adjust=False).mean()
    
    # Calculate MACD line
    macd_line = ema_fast - ema_slow
    
    # Calculate Signal line
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    
    # Calculate Histogram
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram

def add_technical_indicators(df, close_col='Close', volume_col='Volume', spread_col='Spread'):
    """
    Add technical indicators to the DataFrame.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame containing financial data
    close_col : str, optional
        The name of the column containing close prices, default is 'Close'
    volume_col : str, optional
        The name of the column containing volume data, default is 'Volume'
    spread_col : str, optional
        The name of the column containing spread data, default is 'Spread'
    
    Returns:
    --------
    pandas.DataFrame
        The DataFrame with added technical indicators
    """
    # Make a copy of the DataFrame to avoid modifying the original
    df_copy = df.copy()
    
    # Momentum indicators
    df_copy['RSI'] = calculate_rsi(df_copy[close_col], period=14)
    
    # Trend indicators
    df_copy['MA50'] = calculate_sma(df_copy[close_col], period=50)
    df_copy['MACD'], df_copy['MACD_Signal'], _ = calculate_macd(df_copy[close_col], 
                                                               fast_period=12, 
                                                               slow_period=26, 
                                                               signal_period=9)
    
    # Volume indicators
    if volume_col in df_copy.columns:
        df_copy['MA50_Volume'] = df_copy[volume_col].rolling(window=50).mean().shift(1)
        df_copy['Volume_Ratio'] = df_copy[volume_col] / df_copy['MA50_Volume']
    
    # Spread indicators
    if spread_col in df_copy.columns:
        df_copy['MA50_Spread'] = df_copy[spread_col].rolling(window=50).mean().shift(1)
        df_copy['Spread_Ratio'] = df_copy[spread_col] / df_copy['MA50_Spread']
    
    return df_copy

def process_data_with_indicators(input_path, output_path=None, drop_na=True, datetime_col='DateTime'):
    """
    Load data, compute indicators, and save the processed data.
    
    Parameters:
    -----------
    input_path : str
        Path to the CSV file containing the financial data
    output_path : str, optional
        Path to save the processed data, default is None (no saving)
    drop_na : bool, optional
        Whether to drop rows with NaN values, default is True
    datetime_col : str, optional
        Name of the datetime column, default is 'DateTime'
    
    Returns:
    --------
    pandas.DataFrame
        The processed DataFrame with technical indicators
    """
    # Load data
    df = pd.read_csv(input_path)
    
    # Convert datetime column to proper format if it exists
    if datetime_col in df.columns:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Drop rows with NaN values if specified
    if drop_na:
        df = df.dropna()
    
    # Save to file if output path is provided
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Saved processed data to {output_path}")
    
    return df

if __name__ == "__main__":
    # Example usage
    input_file = '../data/processed/EURUSD_with_sessions.csv'
    output_file = "../data/processed/EURUSD_with_features.csv"
    
    df = process_data_with_indicators(input_file, output_file)
    print(f"Added technical indicators to data. Shape: {df.shape}")
