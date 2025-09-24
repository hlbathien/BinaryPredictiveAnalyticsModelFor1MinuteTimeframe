import pandas as pd
import argparse

def generate_features(df):
    """
    Generate basic features from OHLC data
    
    Parameters:
    df (pandas.DataFrame): DataFrame with OHLC data
    
    Returns:
    pandas.DataFrame: DataFrame with added basic features
    """
    # Basic features from original data remain as is (Open, High, Low, Close)
    # Note: Volume will be removed
    
    # Size = absolute difference between close and open
    df['Size'] = abs(df['Close'] - df['Open'])
    
    # Direction: 1 = up, 0 = return (close = open), -1 = down
    df['Direction'] = 0
    df.loc[df['Close'] > df['Open'], 'Direction'] = 1
    df.loc[df['Close'] < df['Open'], 'Direction'] = -1
    
    # Calculate wicks
    df['Top_wick'] = df['High'] - df[['Open', 'Close']].max(axis=1)
    df['Bottom_wick'] = df[['Open', 'Close']].min(axis=1) - df['Low']
    
    # Remove Volume and Volume_Ratio columns
    columns_to_drop = ['Volume']
    if 'Volume_Ratio' in df.columns:
        columns_to_drop.append('Volume_Ratio')
    if 'Target' in df.columns:
        columns_to_drop.append('Target')
    
    df = df.drop(columns=columns_to_drop, errors='ignore')
    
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
    output_path = "../data/processed/data_M1.csv"
    
    print(f"Loading data from {input_path}...")
    df = load_data(input_path)
    
    print("Generating features...")
    df_processed = generate_features(df)
    
    # 4 original features (OHLC) remain, Volume removed
    print(f"Generated {len(df_processed.columns) - 4} new features")
    print(f"Dropped {len(df) - len(df_processed)} rows with NaN values")
    
    save_data(df_processed, output_path)
    
    # Display a sample of the processed data
    print("\nSample of processed data:")
    print(df_processed.head())

if __name__ == "__main__":
    main()
