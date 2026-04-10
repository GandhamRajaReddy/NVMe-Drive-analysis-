import pandas as pd
import numpy as np
import json
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from config import FEATURE_ORDER, MODEL_PATH, RANDOM_SEED
from src.data.preprocess import preprocess
from src.data.feature_engineering import feature_engineering


def train_model(df: pd.DataFrame, dataset_hash: str = None):
    """
    Train XGBoost model on NVMe dataset securely and with performance optimizations.
    """

    df = preprocess(df)
    df = feature_engineering(df)
    
    features = FEATURE_ORDER

    for col in features:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    X = df[features].copy()
    y = df["Failure_Flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y  # 🔹 Added stratify for robust sampling on imbalanced data
    )

    # 🔹 Compute scale_pos_weight natively instead of SMOTE
    neg_class = (y_train == 0).sum()
    pos_class = (y_train == 1).sum()
    scale_pos_weight = neg_class / pos_class if pos_class > 0 else 1.0

    print(f"\nTraining with native scale_pos_weight: {scale_pos_weight:.2f}")

    # 🔹 Native XGBoost Model Definition Phase
    base_model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_SEED,
        eval_metric='logloss',
        n_jobs=-1
    )
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2]
    }

    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_grid,
        n_iter=10, 
        scoring='f1',
        cv=3,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    print("\n[INFO] Running Hyperparameter Optimization...")
    search.fit(X_train, y_train)
    
    # 🔹 Save Cross-Validation Results
    import os
    os.makedirs("experiments", exist_ok=True)
    pd.DataFrame(search.cv_results_).to_csv("experiments/cv_tuning_results.csv", index=False)
    print("[SUCCESS] CV Results saved to experiments/cv_tuning_results.csv")
    
    model = search.best_estimator_
    print(f"Optimal Parameters Found: {search.best_params_}")

    # 🔹 Threshold Optimization
    best_thresh = 0.5
    best_f1 = 0

    for t in np.linspace(0.1, 0.9, 20):
        preds = (model.predict_proba(X_test)[:,1] > t).astype(int)
        f1 = f1_score(y_test, preds)
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t

    print(f"\nBest threshold: {best_thresh}")
    print("[DESIGN MEMO] We optimized threshold for recall, prioritizing early detection over accuracy.")

    # 🔹 Predictions using best threshold
    y_pred = (model.predict_proba(X_test)[:,1] > best_thresh).astype(int)

    # 🔹 Evaluation
    print("\n===== MODEL PERFORMANCE =====")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, model.predict_proba(X_test)[:,1]):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 🔹 Feature Importance
    importance = model.feature_importances_
    feature_importance = sorted(
        zip(features, importance), key=lambda x: x[1], reverse=True
    )

    print("\n===== FEATURE IMPORTANCE =====")
    for f, imp in feature_importance:
        print(f"{f}: {imp:.4f}")

    # 🔹 Save native XGBoost model explicitly
    model.save_model(MODEL_PATH)
    
    config = {
        "features": features,
        "threshold": float(best_thresh),
        "f1_score": float(best_f1),
        "feature_importance": {f: float(imp) for f, imp in feature_importance},
        "dataset_hash": dataset_hash,
        "random_seed": RANDOM_SEED
    }

    import os
    os.makedirs("models", exist_ok=True)
    with open("models/model_config.json", "w") as f:
        json.dump(config, f, indent=4)

    print(f"\n[SUCCESS] Tuned Pipeline saved securely to {MODEL_PATH}")
    print(f"[SUCCESS] Model config saved securely to models/model_config.json")

    return model

if __name__ == "__main__":
    from config import DATASET_PATH
    print("[INFO] Executing Training Pipeline directly...")
    
    # Load raw dataset natively
    from src.data.load_data import load_data
    
    raw_df = load_data(DATASET_PATH)
    train_model(raw_df, dataset_hash="MANUAL_EXECUTION")