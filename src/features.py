import pandas as pd
import argparse
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

def generate_features(df):
    """
    Generate technical indicators and features from OHLC data
    
    Parameters:
    df (pandas.DataFrame): DataFrame with OHLC data
    
    Returns:
    pandas.DataFrame: DataFrame with added technical indicators
    """
    df['ema_20'] = EMAIndicator(df['Close'], window=20).ema_indicator()
    df['rsi_14'] = RSIIndicator(df['Close'], window=14).rsi()
    bb = BollingerBands(df['Close'], window=20, window_dev=2)
    df['bb_high'] = bb.bollinger_hband()
    df['bb_low'] = bb.bollinger_lband()
    df['return'] = df['Close'].pct_change(1)  # Single return feature - % change after each bar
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
    df_to_save.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")

def main():
    """
    Main function to process the data
    """
    # Hardcoded file paths
    input_path = "../data/processed/combined_15min_bars.csv"
    output_path = "../data/processed/data_with_features.csv"
    
    print(f"Loading data from {input_path}...")
    df = load_data(input_path)
    
    print("Generating features...")
    df_processed = generate_features(df)
    
    print(f"Generated {len(df_processed.columns) - 5} new features")
    print(f"Dropped {len(df) - len(df_processed)} rows with NaN values")
    
    save_data(df_processed, output_path)
    
    # Display a sample of the processed data
    print("\nSample of processed data:")
    print(df_processed.head())

if __name__ == "__main__":
    main()