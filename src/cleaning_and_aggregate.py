import os
import pandas as pd
import numpy as np
from pathlib import Path

def clean_data(file_path):
    """
    Process a single CSV file containing financial time-series data into 15-minute bars.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file to process
        
    Returns:
    --------
    pandas.DataFrame
        Cleaned and processed dataframe with 15-minute bars
    """
    try:
        print(f"Processing file: {file_path}")
        
        # Read the CSV file
        # Based on the example format: "20000530 172700;0.930200;0.930200;0.930200;0.930200;0"
        df = pd.read_csv(file_path, sep=';', header=None, 
                         names=['DateTime', 'Open', 'High', 'Low', 'Close', 'Volume'])
        
        # Convert DateTime to datetime format
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        
        # Set DateTime as index
        df.set_index('DateTime', inplace=True)
        
        # Handle missing values - forward fill and drop remaining NAs
        df.fillna(method='ffill', inplace=True)
        df.dropna(inplace=True)
        
        # First resample data to 1-minute intervals
        df_1min = df.resample('1Min').agg({
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum'
        })
        
        # Forward fill after resampling to ensure all minutes have values
        df_1min.fillna(method='ffill', inplace=True)
        
        # Now aggregate to 15-minute bars
        df = df_1min.resample('15Min').agg({
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum'
        })
        
        # Forward fill after resampling to ensure all 15-minute intervals have values
        df.fillna(method='ffill', inplace=True)
        
        # Create binary target column (1 if next close price > current close, 0 otherwise)
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        
        # Drop the last row since it will have a NaN target
        df = df.iloc[:-1]
        
        print(f"Successfully processed {len(df)} rows (15-minute bars) from {file_path}")
        
        return df
        
    except Exception as e:
        print(f"Error processing file {file_path}: {str(e)}")
        return pd.DataFrame()  # Return empty DataFrame on error

def process_all_files(input_dir):
    """
    Process all CSV files in a directory and combine them.
    
    Parameters:
    -----------
    input_dir : str
        Path to the directory containing CSV files
        
    Returns:
    --------
    pandas.DataFrame
        Combined dataframe from all processed files
    """
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"Error: Input directory {input_dir} does not exist.")
        return pd.DataFrame()
    
    all_data = []
    
    csv_files = list(input_path.glob('*.csv'))
    print(f"Found {len(csv_files)} CSV files in {input_dir}")
    
    for file_path in csv_files:
        df = clean_data(str(file_path))
        if not df.empty:
            all_data.append(df)
    
    if not all_data:
        print("No data was processed successfully.")
        return pd.DataFrame()
    
    # Combine all dataframes
    combined_df = pd.concat(all_data)
    
    # Sort by datetime
    combined_df.sort_index(inplace=True)
    
    # Remove duplicate indices
    combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
    
    print(f"Combined dataset has {len(combined_df)} rows.")
    
    return combined_df

def main():
    """
    Main function to control the workflow.
    """
    input_dir = "../data/raw"
    output_dir = "../data/processed"
    
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    if not output_path.exists():
        print(f"Creating output directory {output_dir}")
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Process all files
    print("Starting data cleaning and 15-minute bar aggregation process...")
    combined_df = process_all_files(input_dir)
    
    if not combined_df.empty:
        # Save the combined dataframe
        output_file = output_path / "combined_15min_bars.csv"
        combined_df.to_csv(output_file)
        print(f"Saved combined 15-minute bars dataset to {output_file}")
        
        # Print summary statistics
        print("\nSummary Statistics:")
        print(f"Total rows: {len(combined_df)}")
        print(f"Date range: {combined_df.index.min()} to {combined_df.index.max()}")
        print(f"Target distribution: {combined_df['Target'].value_counts(normalize=True).to_dict()}")
    else:
        print("No data to save. Process completed with errors.")

if __name__ == "__main__":
    main()
