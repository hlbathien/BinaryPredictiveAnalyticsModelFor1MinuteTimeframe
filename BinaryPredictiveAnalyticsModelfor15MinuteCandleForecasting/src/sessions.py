import pandas as pd
from datetime import datetime

def is_asia_session(dt):
    """
    Check if the datetime is in the Asia trading session.
    Fixed time: 21:00-09:00 UTC (9:00 pm to 9:00 am)
    """
    hour = dt.hour
    return hour >= 21 or hour < 9

def is_london_session(dt):
    """
    Check if the datetime is in the London trading session.
    Fixed time: 07:00-16:00 UTC (7:00 am to 4:00 pm)
    """
    hour = dt.hour
    return 7 <= hour < 16

def is_ny_session(dt):
    """
    Check if the datetime is in the New York trading session.
    Fixed time: 13:00-22:00 UTC (1:00 pm to 10:00 pm)
    """
    hour = dt.hour
    return 13 <= hour < 22

def add_session_columns(df, datetime_col='DateTime'):
    """
    Add columns for trading sessions to the DataFrame.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to add columns to
    datetime_col : str, optional
        The name of the column containing datetime values, default is 'DateTime'
    
    Returns:
    --------
    pandas.DataFrame
        The DataFrame with added columns for trading sessions
    """
    # Make a copy of the DataFrame to avoid modifying the original
    df_copy = df.copy()
    
    # Ensure the datetime column is in datetime format
    if not pd.api.types.is_datetime64_any_dtype(df_copy[datetime_col]):
        df_copy[datetime_col] = pd.to_datetime(df_copy[datetime_col])
    
    # Add columns for each trading session
    df_copy['isAsia'] = df_copy[datetime_col].apply(lambda x: int(is_asia_session(x)))
    df_copy['isLondon'] = df_copy[datetime_col].apply(lambda x: int(is_london_session(x)))
    df_copy['isNewYork'] = df_copy[datetime_col].apply(lambda x: int(is_ny_session(x)))
    
    return df_copy

def process_eurusd_data():
    """
    Import EURUSD_clean.csv, add trading session columns, and export to EURUSD_with_sessions.csv
    
    Returns:
    --------
    pandas.DataFrame
        The processed DataFrame with trading session columns
    """
    # Import the data
    input_path = '../data/processed/EURUSD_M15_clean.csv'
    output_path = '../data/processed/EURUSD_with_sessions.csv'
    
    print(f"Importing data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Add session columns
    print("Adding trading session columns...")
    df_with_sessions = add_session_columns(df, datetime_col='DateTime')
    
    # Export the processed data
    print(f"Exporting processed data to {output_path}...")
    df_with_sessions.to_csv(output_path, index=False)
    
    print("Processing complete!")
    return df_with_sessions

if __name__ == "__main__":
    process_eurusd_data()
