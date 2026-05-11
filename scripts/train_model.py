import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, f1_score, auc
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap
import pickle
import matplotlib.pyplot as plt
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(filepath="data/processed_creditcard.csv"):
    logger.info(f"Loading processed data from {filepath}...")
    df = pd.read_csv(filepath)
    X = df.drop(['Class', 'Time'], axis=1, errors='ignore')
    y = df['Class']
    return X, y

def handle_imbalance(X_train, y_train):
    logger.info("Applying SMOTE to handle class imbalance on training data...")
    # Apply SMOTE with a sampling strategy to get a balanced but not fully oversampled dataset
    # E.g., oversample minority class to 10% of majority class to save time and prevent overfitting
    smote = SMOTE(sampling_strategy=0.1, random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(f"Original training shape: {X_train.shape}, After SMOTE: {X_res.shape}")
    return X_res, y_res

def train_and_evaluate(X, y, model_dir="models"):
    logger.info("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    X_train_res, y_train_res = handle_imbalance(X_train, y_train)

    # Calculate scale_pos_weight based on SMOTE-resampled data
    scale_pos_weight = len(y_train_res[y_train_res == 0]) / len(y_train_res[y_train_res == 1])
    
    logger.info("Training XGBoost Classifier...")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss',
        n_jobs=-1
    )
    model.fit(X_train_res, y_train_res)

    logger.info("Evaluating Model...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    
    logger.info(f"AUC-ROC Score: {roc_auc:.4f}")
    logger.info(f"F1 Score: {f1:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred))

    # Plot Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    logger.info(f"PR-AUC Score: {pr_auc:.4f}")
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'XGBoost (PR-AUC = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True)
    
    pr_curve_path = os.path.join(model_dir, "pr_curve.png")
    plt.savefig(pr_curve_path)
    logger.info(f"Saved Precision-Recall curve to {pr_curve_path}")

    return model, X_train_res

def save_artifacts(model, X_train_sample, model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "fraud_model.pkl")
    logger.info(f"Saving model to {model_path}...")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
        
    logger.info("Fitting SHAP explainer...")
    # Using TreeExplainer for XGBoost. Use a background sample for efficiency if needed.
    explainer = shap.TreeExplainer(model)
    
    explainer_path = os.path.join(model_dir, "explainer.pkl")
    logger.info(f"Saving SHAP explainer to {explainer_path}...")
    with open(explainer_path, "wb") as f:
        pickle.dump(explainer, f)
        
    logger.info("All artifacts saved successfully.")

if __name__ == "__main__":
    try:
        X, y = load_data()
        model, X_train_res = train_and_evaluate(X, y)
        
        # We save a smaller background set for SHAP to avoid bloated files
        X_background = X_train_res.sample(n=1000, random_state=42)
        save_artifacts(model, X_background)
        
        logger.info("Model training pipeline executed successfully!")
    except Exception as e:
        logger.error(f"Model training pipeline failed: {e}")