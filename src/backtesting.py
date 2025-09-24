import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import pickle
from tqdm import tqdm
import time
import datetime

def load_trained_model(model_path="../models/lstm_model.keras"):
    """
    Load a trained model
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model
        
    Returns:
    --------
    keras.Model
        Loaded model
    """
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)
    print("Model loaded successfully")
    return model

def evaluate_model_metrics(y_true, y_pred):
    """
    Calculate basic evaluation metrics
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels (binary)
        
    Returns:
    --------
    dict
        Dictionary of evaluation metrics
    """
    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Print metrics
    print(f"Accuracy (Win Rate): {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    # Calculate win rate by class
    true_positives = cm[1, 1]
    total_positives = cm[1, 0] + cm[1, 1]
    true_negatives = cm[0, 0]
    total_negatives = cm[0, 0] + cm[0, 1]
    
    long_win_rate = true_positives / max(total_positives, 1)
    short_win_rate = true_negatives / max(total_negatives, 1)
    
    print(f"Long Win Rate: {long_win_rate:.4f}")
    print(f"Short Win Rate: {short_win_rate:.4f}")
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'long_win_rate': long_win_rate,
        'short_win_rate': short_win_rate
    }

def simulate_trading(df, predictions, price_col='Close', initial_capital=10000, 
                      transaction_cost=0.0001, use_position_sizing=False):
    """
    Simulate trading based on model predictions
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with price data
    predictions : array-like
        Binary predictions (0 for down, 1 for up)
    price_col : str
        Column name for the price to trade
    initial_capital : float
        Initial capital for trading
    transaction_cost : float
        Transaction cost as a percentage of trade value
    use_position_sizing : bool
        Whether to use dynamic position sizing
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with trading results
    """
    # Create a copy of the dataframe for results
    results = df.copy()
    
    # Add predictions to results
    results['pred'] = predictions
    
    # Calculate actual returns
    results['actual_return'] = results[price_col].pct_change().shift(-1)
    results['actual_return'] = results['actual_return'].fillna(0)
    
    # Calculate strategy returns
    # When pred=1 (up), we go long: return is actual return
    # When pred=0 (down), we go short: return is negative of actual return
    results['strategy_return'] = results['pred'] * results['actual_return'] + \
                                (1 - results['pred']) * (-results['actual_return'])
    
    # Apply transaction costs - assume we trade on every signal
    results['cost'] = transaction_cost  # Cost applies to every trade
    
    # Calculate net returns after costs
    results['net_return'] = results['strategy_return'] - results['cost']
    
    # Calculate cumulative returns (equity curve)
    results['equity'] = (1 + results['net_return']).cumprod() * initial_capital
    
    # Track positions (1 for long, -1 for short, 0 for no position)
    results['position'] = results['pred'] * 2 - 1  # Convert 0/1 to -1/1
    
    # Calculate when positions change (to count trades)
    results['position_change'] = results['position'].diff().fillna(0)
    results['trade'] = results['position_change'] != 0
    
    # Calculate consecutive wins and losses
    results['win'] = results['net_return'] > 0
    
    return results

def calculate_performance_metrics(results):
    """
    Calculate detailed performance metrics
    
    Parameters:
    -----------
    results : pandas.DataFrame
        DataFrame with trading simulation results
        
    Returns:
    --------
    dict
        Dictionary of performance metrics
    """
    # Calculate drawdowns
    results['peak'] = results['equity'].cummax()
    results['drawdown'] = (results['equity'] - results['peak']) / results['peak']
    max_drawdown = results['drawdown'].min()
    
    # Calculate win rate
    total_trades = results['trade'].sum()
    winning_trades = (results['trade'] & results['win']).sum()
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    # Calculate returns
    total_return = results['equity'].iloc[-1] / results['equity'].iloc[0] - 1
    annualized_return = (1 + total_return) ** (252 / len(results)) - 1  # Assuming 252 trading days
    
    # Calculate Sharpe Ratio (annualized)
    daily_returns = results['net_return']
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0
    
    # Calculate profit factor
    gross_profits = results.loc[results['net_return'] > 0, 'net_return'].sum()
    gross_losses = abs(results.loc[results['net_return'] < 0, 'net_return'].sum())
    profit_factor = gross_profits / gross_losses if gross_losses > 0 else float('inf')
    
    # Average win/loss
    avg_win = results.loc[results['net_return'] > 0, 'net_return'].mean() if len(results.loc[results['net_return'] > 0]) > 0 else 0
    avg_loss = results.loc[results['net_return'] < 0, 'net_return'].mean() if len(results.loc[results['net_return'] < 0]) > 0 else 0
    
    # Risk-reward ratio
    risk_reward = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    
    # Print results
    print("\n===== Performance Metrics =====")
    print(f"Total Return: {total_return:.4f}")
    print(f"Annualized Return: {annualized_return:.4f}")
    print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
    print(f"Max Drawdown: {max_drawdown:.4f}")
    print(f"Win Rate: {win_rate:.4f}")
    print(f"Profit Factor: {profit_factor:.4f}")
    print(f"Risk-Reward Ratio: {risk_reward:.4f}")
    print(f"Total Trades: {total_trades}")
    
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'risk_reward': risk_reward,
        'total_trades': total_trades
    }

def plot_equity_curve(results, save_path=None):
    """
    Plot the equity curve and drawdowns
    
    Parameters:
    -----------
    results : pandas.DataFrame
        DataFrame with trading simulation results
    save_path : str or None
        Path to save the plot, if None, the plot is displayed
    """
    plt.figure(figsize=(14, 10))
    
    # Plot equity curve
    plt.subplot(2, 1, 1)
    plt.plot(results.index, results['equity'])
    plt.title('Equity Curve')
    plt.xlabel('Date')
    plt.ylabel('Equity')
    plt.grid(True)
    
    # Plot drawdowns
    plt.subplot(2, 1, 2)
    plt.fill_between(results.index, 0, results['drawdown'], color='red', alpha=0.3)
    plt.title('Drawdowns')
    plt.xlabel('Date')
    plt.ylabel('Drawdown')
    plt.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Equity curve plot saved to {save_path}")
    else:
        plt.show()

def plot_confusion_matrix(cm, save_path=None):
    """
    Plot a confusion matrix
    
    Parameters:
    -----------
    cm : numpy.ndarray
        Confusion matrix
    save_path : str or None
        Path to save the plot, if None, the plot is displayed
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix plot saved to {save_path}")
    else:
        plt.show()

def load_test_data(file_path="../data/cache/test_data.pkl"):
    """
    Load test data from cache
    
    Parameters:
    -----------
    file_path : str
        Path to the cached test data
        
    Returns:
    --------
    tuple
        (X_test, y_test, df_test) where df_test is the original DataFrame
    """
    print(f"Loading test data from {file_path}...")
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, tuple) and len(data) >= 2:
        X_test, y_test = data[0], data[1]
        df_test = data[2] if len(data) > 2 else None
        return X_test, y_test, df_test
    else:
        raise ValueError("Cached data format is not as expected")

def run_backtest(model_path="../models/lstm_model.keras",
                test_data_path="../data/cache/test_data.pkl",
                output_dir="../results",
                use_cached_predictions=False,
                transaction_cost=0.0001,
                initial_capital=10000):
    """
    Run a full backtest of the model
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model
    test_data_path : str
        Path to the cached test data
    output_dir : str
        Directory to save results
    use_cached_predictions : bool
        Whether to use cached predictions if available
    transaction_cost : float
        Transaction cost as a percentage of trade value
    initial_capital : float
        Initial capital for trading
        
    Returns:
    --------
    dict
        Dictionary of backtest results
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model = load_trained_model(model_path)
    
    # Load test data
    X_test, y_test, df_test = load_test_data(test_data_path)
    
    # Check if we have the original dataframe
    if df_test is None:
        print("Warning: Original DataFrame not found in cached data. Using synthetic index.")
        df_test = pd.DataFrame(index=range(len(y_test)), data={'Close': np.zeros(len(y_test))})
    
    # Generate predictions or load from cache
    predictions_cache = f"{output_dir}/cached_predictions.npy"
    if use_cached_predictions and os.path.exists(predictions_cache):
        print(f"Loading cached predictions from {predictions_cache}...")
        y_pred_prob = np.load(predictions_cache)
    else:
        print("Generating predictions...")
        start_time = time.time()
        y_pred_prob = model.predict(X_test, verbose=1)
        end_time = time.time()
        print(f"Prediction completed in {end_time - start_time:.2f} seconds")
        
        # Cache predictions
        np.save(predictions_cache, y_pred_prob)
        print(f"Predictions cached to {predictions_cache}")
    
    # Convert probabilities to binary predictions
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Calculate basic metrics
    print("\n===== Model Evaluation Metrics =====")
    metrics = evaluate_model_metrics(y_test, y_pred)
    
    # Plot confusion matrix
    plot_confusion_matrix(metrics['confusion_matrix'], 
                         save_path=f"{output_dir}/confusion_matrix.png")
    
    # Simulate trading
    print("\n===== Running Trading Simulation =====")
    results = simulate_trading(df_test, y_pred, 
                              transaction_cost=transaction_cost,
                              initial_capital=initial_capital)
    
    # Calculate performance metrics
    performance = calculate_performance_metrics(results)
    
    # Plot equity curve
    plot_equity_curve(results, save_path=f"{output_dir}/equity_curve.png")
    
    # Save results to CSV
    results_path = f"{output_dir}/backtest_results.csv"
    results.to_csv(results_path)
    print(f"Backtest results saved to {results_path}")
    
    # Save metrics to text file
    with open(f"{output_dir}/performance_metrics.txt", 'w') as f:
        f.write("===== Model Evaluation Metrics =====\n")
        f.write(f"Accuracy (Win Rate): {metrics['accuracy']:.4f}\n")
        f.write(f"Long Win Rate: {metrics['long_win_rate']:.4f}\n")
        f.write(f"Short Win Rate: {metrics['short_win_rate']:.4f}\n\n")
        
        f.write("===== Performance Metrics =====\n")
        f.write(f"Total Return: {performance['total_return']:.4f}\n")
        f.write(f"Annualized Return: {performance['annualized_return']:.4f}\n")
        f.write(f"Sharpe Ratio: {performance['sharpe_ratio']:.4f}\n")
        f.write(f"Max Drawdown: {performance['max_drawdown']:.4f}\n")
        f.write(f"Win Rate: {performance['win_rate']:.4f}\n")
        f.write(f"Profit Factor: {performance['profit_factor']:.4f}\n")
        f.write(f"Risk-Reward Ratio: {performance['risk_reward']:.4f}\n")
        f.write(f"Total Trades: {performance['total_trades']}\n")
    
    print(f"Performance metrics saved to {output_dir}/performance_metrics.txt")
    
    # Return combined results
    return {
        'model_metrics': metrics,
        'performance': performance,
        'results': results
    }

def main():
    """
    Main function to run the backtesting process
    """
    print("Starting backtesting process...")
    
    # Check if test data exists, otherwise create a mock file
    test_data_path = "../data/cache/test_data.pkl"
    if not os.path.exists(test_data_path):
        print(f"Warning: Test data not found at {test_data_path}")
        print("Please create test data using the modeling.py script")
        print("Or specify the correct path to your test data")
        return
    
    # Run the backtest
    results = run_backtest(
        model_path="../models/lstm_model.keras",
        test_data_path=test_data_path,
        output_dir="../results",
        transaction_cost=0.0001,  # 1 basis point per trade
        initial_capital=10000     # $10,000 initial capital
    )
    
    print("\nBacktesting process completed!")

if __name__ == "__main__":
    main()
