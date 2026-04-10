import os
import shap
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib

from src.data.preprocess import preprocess
from src.data.feature_engineering import feature_engineering


from config import MODEL_PATH, FEATURES, HIGH_RISK, MEDIUM_RISK, FAILURE_THRESHOLD

class InferenceEngine:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
            
        self.model = xgb.XGBClassifier()
        self.model.load_model(MODEL_PATH)
        self.explainer = shap.TreeExplainer(self.model)
        


    def predict_and_explain(self, input_df: pd.DataFrame, explain: bool = False):
        import json

        # ✅ Apply SAME pipeline as training
        input_df = preprocess(input_df)
        input_df = feature_engineering(input_df)

        # 🔹 Dynamically load the optimized threshold
        try:
            with open("models/model_config.json") as f:
                config = json.load(f)
            threshold = config["threshold"]
        except Exception:
            threshold = FAILURE_THRESHOLD

        # 🔹 Lock Prediction features strictly (Ensure order)
        with open("models/model_config.json", "r") as f:
            config = json.load(f)
        locked_features = config["features"]
        input_df = input_df[locked_features].copy()

        # Predict probability for all rows
        probs = self.model.predict_proba(input_df)[:, 1]
        
        predictions = []
        risk_levels = []
        
        for prob in probs:
            predictions.append(int(prob > threshold))
            if prob > HIGH_RISK:
                risk_levels.append("HIGH")
            elif prob > MEDIUM_RISK:
                risk_levels.append("MEDIUM")
            else:
                risk_levels.append("LOW")

        # Compute SHAP values if requested
        shap_impacts = [[] for _ in range(len(input_df))]
        if explain:
            shap_values = self.explainer(input_df)
            for i in range(len(input_df)):
                shap_vals = shap_values.values[i]
                shap_impacts[i] = [{"feature": f, "impact": float(val)} for f, val in zip(FEATURES, shap_vals)]

        return predictions, probs.tolist(), risk_levels, shap_impacts
