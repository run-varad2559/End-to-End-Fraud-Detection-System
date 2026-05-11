from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import desc
import pickle
import numpy as np
import pandas as pd
import os
import logging

from ..schemas.transaction import TransactionCreate, TransactionResponse
from ..models.transaction import TransactionRecord
from ..core.database import get_db

router = APIRouter()
logger = logging.getLogger(__name__)

# Load artifacts safely
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "../../../models")
if not os.path.exists(MODEL_DIR):
    MODEL_DIR = os.path.join(BASE_DIR, "../../models")

MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    logger.info("Loaded model and scaler successfully.")
except Exception as e:
    logger.error(f"Failed to load model or scaler: {e}")
    model = None
    scaler = None

@router.post("/predict", response_model=TransactionResponse)
def predict_fraud(transaction: TransactionCreate, db: Session = Depends(get_db)):
    if not model or not scaler:
        raise HTTPException(status_code=500, detail="Model artifacts not loaded.")

    # 1. Save transaction to DB temporarily (without prediction) or fetch previous to compute rolling features
    # Fetch last 9 transactions ordered by time descending
    prev_transactions = db.query(TransactionRecord).order_by(desc(TransactionRecord.time)).limit(9).all()
    
    # We need to construct the rolling window
    amounts = [t.amount for t in prev_transactions] + [transaction.amount]
    v1s = [t.v1 for t in prev_transactions] + [transaction.v1]
    
    # Calculate engineered features
    hour = (transaction.time // 3600) % 24
    day = transaction.time // (24 * 3600)
    
    amount_rolling_mean_10 = np.mean(amounts)
    amount_rolling_std_10 = np.std(amounts, ddof=1) if len(amounts) > 1 else 0.0
    v1_rolling_mean_10 = np.mean(v1s)
    
    # Construct feature DataFrame in the exact order expected by the scaler
    # Note: Our pipeline preserved V1-V28, then Amount, hour, day, etc. 
    # Let's recreate the exact column structure from the training data:
    # During training, df had: V1...V28, Amount, hour, day, Amount_rolling_mean_10, Amount_rolling_std_10, V1_rolling_mean_10
    # Actually, during training `df.columns` retained its original order, with new columns appended.
    # original cols: V1-V28, Amount. 
    # Append: hour, day, Amount_rolling_mean_10, Amount_rolling_std_10, V1_rolling_mean_10.
    
    feature_dict = {f"V{i}": getattr(transaction, f"v{i}") for i in range(1, 29)}
    feature_dict["Amount"] = transaction.amount
    feature_dict["hour"] = hour
    feature_dict["day"] = day
    feature_dict["Amount_rolling_mean_10"] = amount_rolling_mean_10
    feature_dict["Amount_rolling_std_10"] = amount_rolling_std_10
    feature_dict["V1_rolling_mean_10"] = v1_rolling_mean_10
    
    df_features = pd.DataFrame([feature_dict])
    
    # We must ensure the columns to scale match exactly.
    # Scaler feature names in during fit:
    features_to_scale = [col for col in df_features.columns if col.startswith('V') or col in ['Amount', 'hour', 'day', 'Amount_rolling_mean_10', 'Amount_rolling_std_10']]
    # Wait, the scaler was fitted on a specific list of features in specific order. 
    # Fortunately, scikit-learn standard scaler relies on column order if passed a numpy array, or matches columns if passed a DataFrame (in newer versions).
    # To be perfectly safe, we use the `scaler.feature_names_in_` if available, or just scale the subset.
    
    try:
        scale_cols = scaler.feature_names_in_
        df_scaled = df_features.copy()
        df_scaled[scale_cols] = scaler.transform(df_features[scale_cols])
    except AttributeError:
        # Fallback if feature_names_in_ is not available
        df_scaled = pd.DataFrame(scaler.transform(df_features), columns=df_features.columns)

    # Predict
    pred_proba = model.predict_proba(df_scaled)[0][1]
    is_fraud = bool(pred_proba > 0.5)
    
    # 2. Save complete record to DB
    db_transaction = TransactionRecord(
        **transaction.dict(),
        fraud_probability=float(pred_proba),
        is_fraud=is_fraud
    )
    db.add(db_transaction)
    db.commit()
    db.refresh(db_transaction)
    
    return db_transaction