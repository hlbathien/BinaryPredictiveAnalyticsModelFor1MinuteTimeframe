import pandas as pd
import os
import glob

def clean_data(input_path="../data/raw", output_path="../data/processed"):
    """
    Clean the raw CSV data for LSTM model training
    
    Parameters:
    input_path (str): Path to the raw data directory
    output_path (str): Path to save the cleaned data
    """
    # Ensure output directory exists
    os.makedirs(output_path, exist_ok=True)
    
    # Get all CSV files in the input directory
    csv_files = glob.glob(os.path.join(input_path, "*.csv"))
    
    for file in csv_files:
        print(f"Processing {file}...")
        
        # Read the raw data, skipping the first row (incorrect header) and using whitespace as delimiter
        df = pd.read_csv(file, delim_whitespace=True, header=None, skiprows=1)
        
        # Set the correct column names - the data has 8 columns, not 7
        df.columns = ["Date", "Time", "Open", "High", "Low", "Close", "Volume", "Spread"]
        
        # Combine Date and Time columns into DateTime
        df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
        df.drop(['Date', 'Time'], axis=1, inplace=True)
        
        # Convert columns to appropriate numeric types
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Spread']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Drop rows with missing values
        df = df.dropna()
        
        # Reorder columns to have DateTime first
        cols = ['DateTime'] + [col for col in df.columns if col != 'DateTime']
        df = df[cols]
        
        # Sort by DateTime
        df = df.sort_values('DateTime')
        
        # Get the base filename for the output
        base_filename = os.path.basename(file).split('.')[0]
        output_file = os.path.join(output_path, f"{base_filename}_clean.csv")
        
        # Save cleaned data
        df.to_csv(output_file, index=False)
        print(f"Saved cleaned data to {output_file}")

if __name__ == "__main__":
    clean_data()
    print("Data cleaning completed.")
