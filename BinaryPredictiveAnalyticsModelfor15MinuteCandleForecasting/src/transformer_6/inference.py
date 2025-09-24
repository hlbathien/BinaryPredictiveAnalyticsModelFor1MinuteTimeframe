import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import logging
from train_model import FinancialTransformer, WINDOW_SIZE, EMBEDDING_DIM, NUM_HEADS, NUM_ENCODER_LAYERS, DROPOUT, NUMERICAL_FEATURES

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ModelInference:
    def __init__(self, model_path=None):
        """Initialize the inference engine with a trained model"""
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_model.pth')
        
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.window_size = WINDOW_SIZE
        self.loaded = False
        
    def load_model(self):
        """Load the trained model from disk"""
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            checkpoint = torch.load(self.model_path, map_location=device)
            
            # Determine input dimension from saved model
            input_dim = checkpoint['model_state_dict']['encoder.embedding.weight'].shape[1]
            logger.info(f"Detected input dimension: {input_dim}")
            
            # Initialize model architecture
            self.model = FinancialTransformer(
                input_dim=input_dim,
                embedding_dim=EMBEDDING_DIM,
                num_heads=NUM_HEADS,
                num_encoder_layers=NUM_ENCODER_LAYERS,
                dropout=DROPOUT
            ).to(device)
            
            # Load weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            logger.info(f"Model loaded successfully (validation accuracy: {checkpoint.get('val_accuracy', 'N/A'):.4f})")
            self.loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def preprocess_data(self, df):
        """Preprocess input data the same way as during training"""
        logger.info("Preprocessing input data")
        
        # Check for required columns and create them if missing
        if 'Direction' not in df.columns:
            df['Direction'] = np.where(df['Close'] > df['Open'], 1, 
                                      np.where(df['Close'] < df['Open'], -1, 0))
        
        if 'Top_wick' not in df.columns:
            df['Top_wick'] = df['High'] - np.maximum(df['Open'], df['Close'])
        
        if 'Bottom_wick' not in df.columns:
            df['Bottom_wick'] = np.minimum(df['Open'], df['Close']) - df['Low']
        
        if 'Size' not in df.columns:
            df['Size'] = df['High'] - df['Low']
        
        if 'Wick' not in df.columns:
            df['Wick'] = df['Top_wick'] + df['Bottom_wick']
        
        if 'Volume_Ratio' not in df.columns and 'Volume' in df.columns:
            # Calculate volume ratio if not present
            df['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(5).mean()
            df['Volume_Ratio'].fillna(1.0, inplace=True)
        
        # Calculate CCWSD: Consecutive Candle With Same Direction
        df['CCWSD'] = 1
        for i in range(1, len(df)):
            if df.iloc[i]['Direction'] == df.iloc[i-1]['Direction']:
                df.loc[df.index[i], 'CCWSD'] = df.loc[df.index[i-1], 'CCWSD'] + 1
        
        # Get available numerical features
        numerical_features = [col for col in NUMERICAL_FEATURES if col in df.columns]
        
        # Handle missing values
        df[numerical_features] = df[numerical_features].fillna(method='ffill').fillna(method='bfill')
        
        # Normalize features
        df[numerical_features] = self.scaler.fit_transform(df[numerical_features])
        
        return df
    
    def create_sequence(self, df):
        """Create a sequence for the model from the latest data"""
        if len(df) < self.window_size:
            logger.error(f"Not enough data points. Need at least {self.window_size}, got {len(df)}")
            return None
        
        # Use the latest window_size data points
        window = df.iloc[-self.window_size:]
        
        # Features to use
        numerical_features = [col for col in NUMERICAL_FEATURES if col in df.columns]
        categorical_features = ['Direction']
        features = numerical_features + categorical_features + ['CCWSD']
        
        # Calculate median Size for the window
        median_size = window['Size'].median()
        
        # Calculate median Wick for the window
        median_wick = window['Wick'].median() if 'Wick' in window.columns else 0
        
        # Calculate Window Direction Dominance (WDD)
        direction_counts = window['Direction'].value_counts()
        up_candles = direction_counts.get(1, 0)
        neutral_candles = direction_counts.get(0, 0)
        total_non_neutral = self.window_size - neutral_candles
        wdd = up_candles / total_non_neutral if total_non_neutral > 0 else 0.5
        
        # Create a features array from the window
        window_features = window[features].values
        
        # Add all calculated metrics as additional features to each row
        window_with_metrics = np.column_stack([
            window_features,
            np.full(self.window_size, median_size),
            np.full(self.window_size, median_wick),
            np.full(self.window_size, wdd)
        ])
        
        # Reshape for model input [batch_size=1, seq_len, features]
        model_input = np.expand_dims(window_with_metrics, axis=0)
        return torch.tensor(model_input, dtype=torch.float32).to(device)
    
    def predict(self, df):
        """Make a prediction for the next candle direction"""
        if not self.loaded:
            if not self.load_model():
                return None
        
        # Preprocess the data
        processed_df = self.preprocess_data(df)
        
        # Create sequence for model input
        model_input = self.create_sequence(processed_df)
        
        if model_input is None:
            return None
        
        # Make prediction
        with torch.no_grad():
            output = self.model(model_input)
            probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
            prediction = int(output.argmax(dim=1).cpu().numpy()[0])
            confidence = float(probabilities[prediction])
        
        # Convert prediction from [0,1,2] to [-1,0,1] format
        prediction_mapped = prediction
        if prediction == 2:
            prediction_mapped = -1
        
        # Create result dictionary
        result = {
            'prediction': prediction_mapped,  # -1 (bearish), 0 (neutral), 1 (bullish)
            'prediction_label': ['Neutral', 'Bullish', 'Bearish'][prediction],
            'confidence': confidence,
            'probabilities': {
                'Neutral': float(probabilities[0]),
                'Bullish': float(probabilities[1]),
                'Bearish': float(probabilities[2])
            }
        }
        
        return result

def load_data_for_inference(file_path):
    """Load data from CSV file for inference"""
    try:
        df = pd.read_csv(file_path, parse_dates=['DateTime'])
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return None

def main():
    """Example usage of the inference module"""
    # Path to the data file
    data_path = "./recent_data.csv"
    
    # Load data
    df = load_data_for_inference(data_path)
    if df is None:
        return
    
    # Initialize and use inference engine
    inference_engine = ModelInference()
    prediction = inference_engine.predict(df)
    
    if prediction:
        print("\n=== PREDICTION RESULTS ===")
        print(f"Predicted direction: {prediction['prediction_label']} (confidence: {prediction['confidence']:.2f})")
        print("Class probabilities:")
        for label, prob in prediction['probabilities'].items():
            print(f"  {label}: {prob:.4f}")
    else:
        print("Failed to make a prediction")

if __name__ == "__main__":
    main()
