import pandas as pd
import os

# Define file paths
input_path = "../data/processed/EURUSD_M15_clean.csv"
output_path = "../data/processed/EURUSD_D1.csv"

# Ensure input path exists
if not os.path.exists(input_path):
    raise FileNotFoundError(f"Input file not found: {input_path}")

# Read the 15-minute data
print(f"Reading data from {input_path}...")
df = pd.read_csv(input_path)

# Try to determine the datetime column
datetime_cols = [col for col in df.columns if any(time_word in col.lower() 
                 for time_word in ['time', 'date', 'datetime'])]

if datetime_cols:
    datetime_col = datetime_cols[0]
    print(f"Using {datetime_col} as the datetime column")
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df.set_index(datetime_col, inplace=True)
else:
    # If no datetime column found, try the first column
    print("No datetime column identified, attempting to use the first column...")
    try:
        df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
        df.set_index(df.columns[0], inplace=True)
    except:
        raise ValueError("Could not find or convert a datetime column")

# Define aggregation rules for OHLCV data
print(f"Aggregating data to daily timeframe...")
agg_dict = {}

# Check for common OHLCV column names
for col in df.columns:
    col_lower = col.lower()
    if 'open' in col_lower:
        agg_dict[col] = 'first'
    elif 'high' in col_lower:
        agg_dict[col] = 'max'
    elif 'low' in col_lower:
        agg_dict[col] = 'min'
    elif 'close' in col_lower:
        agg_dict[col] = 'last'
    elif 'volume' in col_lower or 'vol' in col_lower:
        agg_dict[col] = 'sum'
    elif df[col].dtype in ['int64', 'float64']:
        # For other numeric columns, use mean as default
        agg_dict[col] = 'mean'
    else:
        # For non-numeric columns, use first value
        agg_dict[col] = 'first'

# Perform the resampling
daily_df = df.resample('1D').agg(agg_dict)

# Filter out non-active trading days
print("Filtering out non-active trading days...")

# 1. Remove weekends (Saturday=5, Sunday=6)
daily_df = daily_df[daily_df.index.dayofweek < 5]
print(f"Removed weekend days. {len(daily_df)} trading days remain.")

# 2. Remove days with no activity (if volume column exists)
volume_cols = [col for col in daily_df.columns if 'volume' in col.lower() or 'vol' in col.lower()]
if volume_cols:
    vol_col = volume_cols[0]
    # Remove days with zero or very low volume
    min_volume_threshold = 0.001  # Adjust based on data characteristics
    active_days = daily_df[daily_df[vol_col] > min_volume_threshold]
    print(f"Removed {len(daily_df) - len(active_days)} days with no significant trading activity.")
    daily_df = active_days
else:
    # If no volume column, try to detect no-activity days by checking if OHLC are identical
    ohlc_cols = [col for col in daily_df.columns if any(x in col.lower() for x in ['open', 'high', 'low', 'close'])]
    if len(ohlc_cols) >= 4:
        # If all OHLC values are the same, it might be a non-trading day
        open_col = next((col for col in daily_df.columns if 'open' in col.lower()), None)
        close_col = next((col for col in daily_df.columns if 'close' in col.lower()), None)
        
        if open_col and close_col:
            daily_df = daily_df[daily_df[open_col] != daily_df[close_col]]
            print(f"Removed days where open equals close (potential non-trading days).")

print(f"Final dataset contains {len(daily_df)} active trading days.")

# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Save the aggregated data
print(f"Saving aggregated data to {output_path}...")
daily_df.to_csv(output_path)

print("Aggregation completed successfully.")
