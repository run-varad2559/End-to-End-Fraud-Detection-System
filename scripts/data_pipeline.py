import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import subprocess
import zipfile
import logging
import pickle

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def download_dataset(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, "creditcard.csv")
    zip_filepath = os.path.join(data_dir, "creditcardfraud.zip")
    
    if os.path.exists(filepath):
        logger.info(f"Dataset already exists at {filepath}. Skipping download.")
        return filepath

    logger.info("Downloading dataset using Kaggle API...")
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud", "-p", data_dir], check=True)
        logger.info("Extracting dataset...")
        with zipfile.ZipFile(zip_filepath, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        os.remove(zip_filepath)
        logger.info("Download and extraction complete.")
    except Exception as e:
        logger.warning(f"Failed to download dataset. Kaggle API might not be configured. Error: {e}")
        logger.info("Generating a synthetic dataset for testing purposes...")
        
        # Generate synthetic data with same columns
        np.random.seed(42)
        n_samples = 10000
        data = {
            'Time': np.linspace(0, 172792, n_samples)
        }
        for i in range(1, 29):
            data[f'V{i}'] = np.random.randn(n_samples)
        
        data['Amount'] = np.random.exponential(scale=100, size=n_samples)
        
        # Imbalanced target (1% fraud)
        data['Class'] = np.random.choice([0, 1], size=n_samples, p=[0.99, 0.01])
        
        df_synthetic = pd.DataFrame(data)
        df_synthetic.to_csv(filepath, index=False)
        logger.info(f"Synthetic dataset saved to {filepath}.")
        
    return filepath

def load_data(filepath):
    logger.info(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def feature_engineering(df):
    logger.info("Starting feature engineering...")
    
    # Sort by time to prevent data leakage in rolling aggregates
    df = df.sort_values('Time').reset_index(drop=True)
    
    # Time-based features
    # 'Time' is seconds elapsed between each transaction and the first transaction in the dataset
    df['hour'] = (df['Time'] // 3600) % 24
    df['day'] = df['Time'] // (24 * 3600)

    # Rolling aggregates (e.g., rolling mean and std of Amount, and PCA features like V1)
    logger.info("Calculating rolling aggregates...")
    df['Amount_rolling_mean_10'] = df['Amount'].rolling(window=10, min_periods=1).mean()
    df['Amount_rolling_std_10'] = df['Amount'].rolling(window=10, min_periods=1).std().fillna(0)
    
    df['V1_rolling_mean_10'] = df['V1'].rolling(window=10, min_periods=1).mean()
    
    # Scaling
    logger.info("Applying standard scaling...")
    scaler = StandardScaler()
    # Features to scale: V1-V28, Amount, plus the new ones
    features_to_scale = [col for col in df.columns if col.startswith('V') or col in ['Amount', 'hour', 'day', 'Amount_rolling_mean_10', 'Amount_rolling_std_10', 'V1_rolling_mean_10']]
    
    df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
    
    logger.info("Feature engineering complete.")
    return df, scaler

if __name__ == "__main__":
    data_dir = "data"
    model_dir = "models"
    
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    try:
        dataset_path = download_dataset(data_dir)
        df = load_data(dataset_path)
        processed_df, scaler = feature_engineering(df)
        
        output_path = os.path.join(data_dir, "processed_creditcard.csv")
        logger.info(f"Saving processed data to {output_path}...")
        processed_df.to_csv(output_path, index=False)
        
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        logger.info(f"Saving scaler to {scaler_path}...")
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
            
        logger.info("Data pipeline executed successfully!")
    except Exception as e:
        logger.error(f"Data pipeline failed: {e}")