import pandas as pd
import numpy as np
import ta  # Technical analysis library
from datetime import datetime

def load_data():
    """Load and prepare the 15-minute and daily data."""
    # Load the 15-minute data
    df_m15 = pd.read_csv("../data/processed/EURUSD_M15_clean.csv")
    # Load the daily data
    df_d1 = pd.read_csv("../data/processed/EURUSD_D1.csv")
    
    # Convert datetime columns
    df_m15['DateTime'] = pd.to_datetime(df_m15['DateTime'])
    df_d1['DateTime'] = pd.to_datetime(df_d1['DateTime'])
    
    # Ensure data is sorted by datetime
    df_m15 = df_m15.sort_values('DateTime')
    df_d1 = df_d1.sort_values('DateTime')
    
    return df_m15, df_d1

def calculate_volume_spread_features(df):
    """Calculate volume and spread-related features."""
    # Volume Ratio: Current volume divided by the 50-period moving average of volume (lagged)
    df['volume_ma50'] = df['Volume'].rolling(window=50).mean().shift(1)  # Lagged to avoid look-ahead bias
    df['Volume_Ratio'] = df['Volume'] / df['volume_ma50']
    
    # Spread Ratio: Current spread divided by the 50-period moving average of spread (lagged)
    df['spread_ma50'] = df['Spread'].rolling(window=50).mean().shift(1)  # Lagged to avoid look-ahead bias
    df['Spread_Ratio'] = df['Spread'] / df['spread_ma50']
    
    # Drop intermediate calculation columns
    df.drop(['volume_ma50', 'spread_ma50'], axis=1, inplace=True)
    
    return df

def calculate_technical_indicators(df):
    """Calculate technical indicators based on price data."""
    # RSI: Relative Strength Index (default 14-period)
    df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
    
    # MA50: 50-period simple moving average
    df['MA50'] = ta.trend.SMAIndicator(df['Close'], window=50).sma_indicator()
    
    # MACD: Moving Average Convergence Divergence (fast=12, slow=26, signal=9)
    macd = ta.trend.MACD(df['Close'], window_fast=12, window_slow=26, window_sign=9)
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    
    # Bollinger Bands (20-period with 2 standard deviations)
    bollinger = ta.volatility.BollingerBands(df['Close'], window=20, window_dev=2)
    df['Bollinger_Upper'] = bollinger.bollinger_hband()
    df['Bollinger_Middle'] = bollinger.bollinger_mavg()
    df['Bollinger_Lower'] = bollinger.bollinger_lband()
    
    # Stochastic Oscillator (14-period, %D is 3-period of %K)
    stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'], window=14, smooth_window=3)
    df['Stochastic_K'] = stoch.stoch()
    df['Stochastic_D'] = stoch.stoch_signal()
    
    return df

def calculate_daily_indicators(df_m15, df_d1):
    """Calculate daily indicators and merge them with the 15-minute data."""
    # Calculate daily indicators on the D1 dataframe
    df_d1['Daily_MA50'] = ta.trend.SMAIndicator(df_d1['Close'], window=50).sma_indicator()
    df_d1['Daily_RSI'] = ta.momentum.RSIIndicator(df_d1['Close'], window=14).rsi()
    
    # Daily MACD
    macd = ta.trend.MACD(df_d1['Close'], window_fast=12, window_slow=26, window_sign=9)
    df_d1['Daily_MACD'] = macd.macd()
    
    # Extract date (without time) from both dataframes for merging
    df_m15['date'] = df_m15['DateTime'].dt.date
    df_d1['date'] = df_d1['DateTime'].dt.date
    
    # Select only the needed columns from daily data
    daily_features = df_d1[['date', 'Daily_MA50', 'Daily_RSI', 'Daily_MACD']]
    
    # Merge daily indicators into the M15 dataframe
    df_m15 = pd.merge(df_m15, daily_features, on='date', how='left')
    
    # Drop the temporary date column
    df_m15.drop('date', axis=1, inplace=True)
    
    return df_m15

def calculate_time_features(df):
    """Calculate and one-hot encode time-based features."""
    # Extract hour of day and day of week
    df['hour'] = df['DateTime'].dt.hour
    df['day_of_week'] = df['DateTime'].dt.dayofweek  # 0=Monday, 6=Sunday
    
    # One-hot encode hour of day (0 to 23)
    for hour in range(24):
        df[f'hour_{hour}'] = (df['hour'] == hour).astype(int)
    
    # One-hot encode day of week (using names as specified)
    day_names = {
        0: 'Monday',
        1: 'Tuesday',
        2: 'Wednesday',
        3: 'Thursday',
        4: 'Friday',
        6: 'Sunday'
    }
    
    for day_num, day_name in day_names.items():
        df[f'is{day_name}'] = (df['day_of_week'] == day_num).astype(int)
    
    # Drop the temporary columns used for calculation
    df.drop(['hour', 'day_of_week'], axis=1, inplace=True)
    
    return df

def handle_missing_values(df):
    """Handle missing values in the dataframe."""
    # Fill missing values in calculated features
    numerical_features = [
        'Volume_Ratio', 'Spread_Ratio', 'RSI', 'MA50', 'MACD', 'MACD_Signal',
        'Bollinger_Upper', 'Bollinger_Middle', 'Bollinger_Lower',
        'Stochastic_K', 'Stochastic_D', 'Daily_MA50', 'Daily_RSI', 'Daily_MACD'
    ]
    
    # Forward fill for daily indicators (since they remain constant throughout the day)
    daily_indicators = ['Daily_MA50', 'Daily_RSI', 'Daily_MACD']
    df[daily_indicators] = df[daily_indicators].ffill()  # Updated to use ffill() instead of fillna(method='ffill')
    
    # For other technical indicators, we'll use median imputation
    for col in [c for c in numerical_features if c not in daily_indicators]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    return df

def create_features():
    """Main function to create all features and save the enhanced dataframe."""
    # Load data
    df_m15, df_d1 = load_data()
    
    # Calculate all features
    df_m15 = calculate_volume_spread_features(df_m15)
    df_m15 = calculate_technical_indicators(df_m15)
    df_m15 = calculate_daily_indicators(df_m15, df_d1)
    df_m15 = calculate_time_features(df_m15)
    
    # Handle missing values
    df_m15 = handle_missing_values(df_m15)
    
    # Save the enhanced dataframe
    df_m15.to_csv("../data/processed/EURUSD_M15_with_features.csv", index=False)
    
    return df_m15

if __name__ == "__main__":
    create_features()
