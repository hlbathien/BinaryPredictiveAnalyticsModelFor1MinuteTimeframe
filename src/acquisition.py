from histdata import download_hist_data as dl
from histdata.api import Platform as P, TimeFrame as TF
import datetime
import concurrent.futures
import time

def download_forex_history(pair='eurusd', start_year=None, 
                          time_frame=TF.ONE_MINUTE, platform=P.GENERIC_ASCII):
    # Calculate date range if not specified
    current_date = datetime.datetime.now()
    current_year, current_month = current_date.year, current_date.month
    start_year = start_year or current_year - 5  # Default to 5 years if not specified
    
    print(f"Downloading {pair.upper()} {time_frame} data from {start_year} to {current_year}")
    
    for year in range(start_year, current_year + 1):
        if year < current_year:
            # For past years, download the entire year at once
            try:
                print(f"Downloading {pair.upper()} data for {year}...")
                dl(year=str(year), month=None, pair=pair, 
                   platform=platform, time_frame=time_frame)
                print(f"✓ Downloaded {pair.upper()} data for {year}")
                time.sleep(1)  # Add a small delay to avoid overwhelming the server
            except Exception as e:
                print(f"✗ Failed to download data for {year}: {e}")
        else:
            # For the current year, download month by month up to the current month
            for month in range(1, current_month + 1):
                try:
                    print(f"Downloading {pair.upper()} data for {year}/{month}...")
                    dl(year=str(year), month=str(month), pair=pair, 
                       platform=platform, time_frame=time_frame)
                    print(f"✓ Downloaded {pair.upper()} data for {year}/{month}")
                    time.sleep(1)  # Add a small delay to avoid overwhelming the server
                except Exception as e:
                    print(f"✗ Failed to download data for {year}/{month}: {e}")

# Example usage:
download_forex_history(pair='eurusd', start_year=2000)