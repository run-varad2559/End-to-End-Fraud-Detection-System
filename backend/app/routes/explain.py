from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
import pickle
import numpy as np
import pandas as pd
import os
import logging
import shap

from ..models.transaction import TransactionRecord
from ..core.database import get_db

router = APIRouter()
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "../../../models")
if not os.path.exists(MODEL_DIR):
    MODEL_DIR = os.path.join(BASE_DIR, "../../models")

EXPLAINER_PATH = os.path.join(MODEL_DIR, "explainer.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

try:
    with open(EXPLAINER_PATH, "rb") as f:
        explainer = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    logger.info("Loaded SHAP explainer and scaler successfully.")
except Exception as e:
    logger.error(f"Failed to load SHAP explainer or scaler: {e}")
    explainer = None
    scaler = None

@router.get("/explain/{transaction_id}")
def explain_fraud(transaction_id: int, db: Session = Depends(get_db)):
    if not explainer or not scaler:
        raise HTTPException(status_code=500, detail="Explainer artifacts not loaded.")

    transaction = db.query(TransactionRecord).filter(TransactionRecord.id == transaction_id).first()
    if not transaction:
        raise HTTPException(status_code=404, detail="Transaction not found.")

    # We need to recreate the feature vector exactly as in predict
    # Fetch last 9 transactions before this one
    prev_transactions = db.query(TransactionRecord)\
        .filter(TransactionRecord.time <= transaction.time, TransactionRecord.id != transaction_id)\
        .order_by(TransactionRecord.time.desc()).limit(9).all()
        
    amounts = [t.amount for t in prev_transactions] + [transaction.amount]
    v1s = [t.v1 for t in prev_transactions] + [transaction.v1]
    
    hour = (transaction.time // 3600) % 24
    day = transaction.time // (24 * 3600)
    
    amount_rolling_mean_10 = np.mean(amounts)
    amount_rolling_std_10 = np.std(amounts, ddof=1) if len(amounts) > 1 else 0.0
    v1_rolling_mean_10 = np.mean(v1s)
    
    feature_dict = {f"V{i}": getattr(transaction, f"v{i}") for i in range(1, 29)}
    feature_dict["Amount"] = transaction.amount
    feature_dict["hour"] = hour
    feature_dict["day"] = day
    feature_dict["Amount_rolling_mean_10"] = amount_rolling_mean_10
    feature_dict["Amount_rolling_std_10"] = amount_rolling_std_10
    feature_dict["V1_rolling_mean_10"] = v1_rolling_mean_10
    
    df_features = pd.DataFrame([feature_dict])
    
    try:
        scale_cols = scaler.feature_names_in_
        df_scaled = df_features.copy()
        df_scaled[scale_cols] = scaler.transform(df_features[scale_cols])
    except AttributeError:
        df_scaled = pd.DataFrame(scaler.transform(df_features), columns=df_features.columns)

    # Generate SHAP values
    shap_values = explainer.shap_values(df_scaled)
    
    # Extract feature importance for the single instance
    # shap_values is typically a numpy array of shape (1, n_features) or a list for multi-class
    if isinstance(shap_values, list):
        # For XGBoost it usually returns a list if it's multi-class, but for binary it might be a single array or list of 2
        # Let's assume it returns a single array or list where index 1 is positive class
        vals = shap_values[1][0] if len(shap_values) > 1 else shap_values[0]
    else:
        vals = shap_values[0] if shap_values.ndim == 2 else shap_values

    # Pair features with their SHAP values
    feature_importance = [{"feature": col, "shap_value": float(val)} for col, val in zip(df_scaled.columns, vals)]
    
    # Sort by absolute SHAP value
    feature_importance.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    return {
        "transaction_id": transaction_id,
        "is_fraud": transaction.is_fraud,
        "fraud_probability": transaction.fraud_probability,
        "base_value": float(explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value),
        "explanations": feature_importance[:10]  # Return top 10 most influential features
    }