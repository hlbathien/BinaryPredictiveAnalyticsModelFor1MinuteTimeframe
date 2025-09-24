# Implementation Guide for Binary Predictive Analytics Model

This guide provides a step-by-step implementation for building a binary predictive analytics model to forecast whether the next 15-minute candle on a financial instrument (e.g., forex pair) will close up or down, using data from January 1, 2000, to the present. It incorporates HLOC (High, Low, Open, Close) data, technical indicators, and trading session classification (Asia, London, New York). The guide is designed for beginners, with detailed instructions, mini-explainers, and troubleshooting tips.

## Phase 0: Project Structure

Set up a clear folder structure to organize your project.

```
/project_root
├── data/                # Raw and processed data
├── src/                 # Python scripts
├── models/              # Trained model files
└── notebooks/           # Jupyter notebooks for exploration
```

**Steps**:
1. Create the folder structure using a terminal or file explorer.
2. Initialize a Git repository for version control:
   ```bash
   cd project_root
   git init
   ```

**Mini-Explainer**: *Git* is a tool to track changes in your code, allowing you to revert mistakes or collaborate. A *repository* is like a project folder managed by Git.

**✅ Checklist**:
- Folders created: data, src, models, notebooks.
- Git repository initialized.

**⛑️ Tips**:
- **Pitfall**: Forgetting to commit changes in Git. Run `git add . && git commit -m "Initial setup"` regularly.
- **Fix**: Install Git from [git-scm.com](https://git-scm.com/) if not already installed.

## Phase 1: Data Sourcing & Preparation

### Step 1: Identify Data Sources
For free 15-minute HLOC data from 2000, focus on forex due to limited free stock data.

- **Source**: [HistData.com](https://www.histdata.com/) provides free 1-minute forex data for major pairs (e.g., EUR/USD) from 2000.
- **Access**: Download CSV files manually or via FTP (free, but requires $27 for faster FTP access).
- **Alternative**: For stocks, [FirstRate Data](https://firstratedata.com/) offers 1-minute data since 2000, but it’s paid. Free stock data is often limited to daily intervals or recent years.

**Mini-Explainer**: *HLOC* stands for High, Low, Open, Close prices of a candle, representing price movements in a time interval (here, 15 minutes). *Forex* is the foreign exchange market, trading currency pairs like EUR/USD.

### Step 2: Download Forex Data
1. Visit [HistData.com](https://www.histdata.com/download-free-forex-data/).
2. Select platform (e.g., MetaTrader), timeframe (1-minute), and pair (e.g., EUR/USD).
3. Download CSV files for each year (2000–present).
4. Save files to `data/raw/`.

### Step 3: Aggregate to 15-Minute Intervals
Since HistData provides 1-minute data, aggregate to 15-minute candles using Python.

1. Install Python 3.9+ from [python.org](https://www.python.org/).
2. Install pandas:
   ```bash
   pip install pandas
   ```
3. Create `src/aggregate_data.py`:
   ```python
   import pandas as pd

   # Load 1-minute data
   df = pd.read_csv('data/raw/EURUSD_M1_2000.csv', parse_dates=['Date'])

   # Resample to 15-minute intervals
   df_15m = df.resample('15T', on='Date').agg({
       'Open': 'first',
       'High': 'max',
       'Low': 'min',
       'Close': 'last'
   }).dropna()

   # Save to CSV
   df_15m.to_csv('data/processed/EURUSD_15M_2000.csv')
   ```

**Mini-Explainer**: *Resampling* groups 1-minute data into 15-minute chunks, taking the first Open, max High, min Low, and last Close.

### Step 4: Handle Overlapping Sessions
Trading sessions overlap (e.g., London and New York). Assign candles to the primary session based on start time.

- **Session Times (UTC)**:
  - Asia: 00:00–09:00
  - London: 08:00–17:00
  - New York: 13:00–22:00
- **Recommendation**: Assign to the session where the candle’s start time falls. For overlaps (e.g., 13:00–17:00), prioritize New York as it’s a major market.
- **Justification**: Simplifies classification and avoids duplicating data, which could bias the model.

**Code** (in `src/assign_sessions.py`):
```python
def assign_session(timestamp):
    hour = timestamp.hour
    if 0 <= hour < 9:
        return 'Asia'
    elif 9 <= hour < 13:
        return 'London'
    elif 13 <= hour < 22:
        return 'New York'
    else:
        return 'Asia'

df_15m['Session'] = df_15m.index.map(assign_session)
df_15m.to_csv('data/processed/EURUSD_15M_2000_sessions.csv')
```

**✅ Checklist**:
- Downloaded 1-minute data from HistData.com.
- Aggregated to 15-minute candles.
- Assigned trading sessions to candles.
- Saved processed data to `data/processed/`.

**⛑️ Tips**:
- **Pitfall**: Incorrect timezone handling. Ensure data is in UTC.
- **Fix**: Check CSV timestamps; convert if needed using `pd.to_datetime(df['Date'], utc=True)`.
- **Pitfall**: API rate limits on HistData FTP. Use manual downloads if FTP access is restricted.

## Phase 2: Feature Engineering

### Step 1: Select Technical Indicators
Use Relative Strength Index (RSI), Moving Average (MA), and MACD, computed with TA-Lib.

- **RSI**: Measures momentum (overbought/oversold).
- **MA**: Smooths price data (e.g., 50-period simple moving average).
- **MACD**: Tracks trend and momentum via moving average convergence/divergence.

### Step 2: Install TA-Lib
1. Install TA-Lib:
   - On Windows, download precompiled binaries from [TA-Lib](https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib).
   - On Linux/Mac, follow [TA-Lib GitHub](https://github.com/TA-Lib/ta-lib-python).
   ```bash
   pip install TA-Lib
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy
   ```

### Step 3: Compute Indicators
Create `src/compute_indicators.py`:
```python
import pandas as pd
import talib

# Load data
df = pd.read_csv('data/processed/EURUSD_15M_2000_sessions.csv', parse_dates=['Date'])

# Compute indicators
df['RSI'] = talib.RSI(df['Close'], timeperiod=14)
df['MA50'] = talib.SMA(df['Close'], timeperiod=50)
df['MACD'], df['MACD_Signal'], _ = talib.MACD(df['Close'], fastperiod=12, slowperiod=26, signalperiod=9)

# Drop rows with NaN values
df = df.dropna()

# Save
df.to_csv('data/processed/EURUSD_15M_2000_features.csv')
```

**Mini-Explainer**: *Technical indicators* are mathematical calculations on price data to identify trends or signals. *NaN* (Not a Number) occurs when indicators need prior data (e.g., MA50 needs 50 periods).

**✅ Checklist**:
- Installed TA-Lib and dependencies.
- Computed RSI, MA, and MACD.
- Saved data with features.

**⛑️ Tips**:
- **Pitfall**: TA-Lib installation errors. Ensure NumPy is installed first (`pip install numpy`).
- **Fix**: Use precompiled binaries for Windows or check [TA-Lib docs](https://github.com/TA-Lib/ta-lib-python).

## Phase 3: Model Architecture & Training

### Step 1: Set Up Environment
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```
2. Install libraries:
   ```bash
   pip install tensorflow pandas numpy scikit-learn
   ```

### Step 2: Prepare Data
- **Label**: Create a binary label (1 if next candle’s Close > current Close, else 0).
- **Sequence Window**: Use 60 prior candles (15-minute) as input.

**Code** (in `src/prepare_data.py`):
```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Load data
df = pd.read_csv('data/processed/EURUSD_15M_2000_features.csv', parse_dates=['Date'])

# Create binary label
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
df = df.dropna()

# Features
features = ['Open', 'High', 'Low', 'Close', 'RSI', 'MA50', 'MACD', 'MACD_Signal']
scaler = MinMaxScaler()
df[features] = scaler.fit_transform(df[features])

# Create sequences
sequence_length = 60
X, y = [], []
for i in range(sequence_length, len(df) - 1):
    X.append(df[features].iloc[i-sequence_length:i].values)
    y.append(df['Target'].iloc[i])
X, y = np.array(X), np.array(y)

# Split data (80% train, 20% test)
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
```

### Step 3: Define LSTM Model
Use TensorFlow to build an LSTM with:
- **Layers**: 2 LSTM layers (50 units each), 1 Dense output layer.
- **Activations**: ReLU for LSTM, sigmoid for output.
- **Loss**: Binary cross-entropy.
- **Optimizer**: Adam.
- **Hyperparameters**: Batch size 32, 50 epochs.

**Code** (in `src/train_model.py`):
```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Build model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60, 8), activation='relu'),
    Dropout(0.2),
    LSTM(50, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

# Compile
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Save
model.save('models/lstm_model.h5')
```

**Mini-Explainer**: *LSTM* (Long Short-Term Memory) is a neural network for time-series data, remembering patterns over sequences. *Dropout* prevents overfitting by randomly ignoring neurons during training.

**✅ Checklist**:
- Set up virtual environment.
- Prepared data with sequences and labels.
- Trained and saved LSTM model.

**⛑️ Tips**:
- **Pitfall**: TensorFlow GPU issues. Use CPU if GPU setup fails.
- **Fix**: Install `tensorflow-cpu` instead (`pip install tensorflow-cpu`).

## Phase 4: Session-Based Classification

### Step 1: Incorporate Session Tags
Sessions are already in the dataset (`Session` column). Encode as one-hot features.

**Code** (update `src/prepare_data.py`):
```python
# Add to prepare_data.py
from sklearn.preprocessing import OneHotEncoder

# One-hot encode sessions
encoder = OneHotEncoder(sparse=False)
session_encoded = encoder.fit_transform(df[['Session']])
session_df = pd.DataFrame(session_encoded, columns=encoder.categories_[0], index=df.index)

# Combine with features
df = pd.concat([df[features], session_df], axis=1)
features.extend(encoder.categories_[0].tolist())
```

**Mini-Explainer**: *One-hot encoding* converts categories (e.g., Asia) into binary columns (e.g., Asia=1, London=0, New York=0).

### Step 2: Options for Overlaps
- **Option 1**: Assign to primary session (recommended, as implemented).
- **Option 2**: Duplicate candles for both sessions (increases data but may bias model).
- **Option 3**: Drop overlapping candles (reduces data, not ideal).

**✅ Checklist**:
- Added session features to dataset.
- Chose primary session assignment.

**⛑️ Tips**:
- **Pitfall**: Mismatched session times. Verify UTC alignment.
- **Fix**: Cross-check with market hours on [Investopedia](https://www.investopedia.com/).

## Phase 5: Web-Based Inference Interface

### Step 1: Scrape TradingView Data
Fetch recent 15-minute HLOC data from [TradingView](https://www.tradingview.com/).

1. Install libraries:
   ```bash
   pip install requests beautifulsoup4
   ```
2. Create `src/scrape_tradingview.py`:
   ```python
   import requests
   from bs4 import BeautifulSoup

   url = 'https://www.tradingview.com/symbols/EURUSD/?timeframe=15m'
   headers = {'User-Agent': 'Mozilla/5.0'}
   response = requests.get(url, headers=headers)
   soup = BeautifulSoup(response.text, 'html.parser')

   # Note: TradingView’s structure may change; inspect HTML
   price_data = soup.select('.price-data')  # Placeholder selector
   # Parse HLOC (requires custom parsing based on HTML)
   ```

**Mini-Explainer**: *Web scraping* extracts data from websites. *BeautifulSoup* parses HTML to find elements like prices.

### Step 2: Integrate Inference
Create `src/infer.py`:
```python
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model

# Load model and scaler (saved earlier)
model = load_model('models/lstm_model.h5')

# Assume scraped_data is a DataFrame with HLOC
# Compute indicators (as in Phase 2)
# Prepare sequence (as in Phase 3)
prediction = model.predict(X_new)
print('Next candle up' if prediction[0] > 0.5 else 'Next candle down')
```

**✅ Checklist**:
- Set up scraping script.
- Integrated model inference.

**⛑️ Tips**:
- **Pitfall**: TradingView blocks requests. Use headers or rotate IPs.
- **Fix**: Check [Requests docs](https://requests.readthedocs.io/).

## Phase 6: Deployment & Usage

### Step 1: Package Model
Use Docker to ensure consistency.

1. Install Docker from [docker.com](https://www.docker.com/).
2. Create `Dockerfile`:
   ```dockerfile
   FROM python:3.9
   WORKDIR /app
   COPY . .
   RUN pip install -r requirements.txt
   CMD ["python", "src/infer.py"]
   ```
3. Create `requirements.txt`:
   ```text
   pandas
   numpy
   tensorflow
   ta-lib
   requests
   beautifulsoup4
   scikit-learn
   ```

### Step 2: Schedule Predictions
Run every 15 minutes using cron:
```bash
crontab -e
# Add:
*/15 * * * * docker run my_image
```

**Mini-Explainer**: *Docker* packages your app with dependencies. *Cron* schedules tasks.

**✅ Checklist**:
- Created Docker image.
- Scheduled predictions.

**⛑️ Tips**:
- **Pitfall**: Docker permission errors. Run with `sudo`.
- **Fix**: See [Docker docs](https://docs.docker.com/).