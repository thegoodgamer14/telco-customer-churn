import argparse
import os
import pandas as pd
import json
import joblib
from xgboost import XGBClassifier

def _load_data(folder_path, X_filename, y_filename):
    """Safely loads data from SageMaker's mounting directory."""
    X_path = os.path.join(folder_path, X_filename)
    y_path = os.path.join(folder_path, y_filename)
    
    if os.path.exists(X_path) and os.path.exists(y_path):
        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).values.ravel()
        return X, y
    else:
        print(f"Directory contents: {os.listdir(folder_path)}")
        raise FileNotFoundError(f"Could not find {X_path} or {y_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument('--max_depth', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--subsample', type=float, default=0.9)
    parser.add_argument('--colsample_bytree', type=float, default=0.7)
    parser.add_argument('--min_child_weight', type=int, default=1)
    
    # SageMaker specific environments
    parser.add_argument('--output-data-dir', type=str, default=os.environ.get('SM_OUTPUT_DATA_DIR'))
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--test', type=str, default=os.environ.get('SM_CHANNEL_TEST'))

    args = parser.parse_args()

    # 1. Load data
    print("Loading data...")
    X_train, y_train = _load_data(args.train, "X_train.csv", "y_train.csv")
    
    print(f"Train data size: {X_train.shape}")
    
    # Compute scale_pos_weight for imbalance
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Calculated scale_pos_weight: {scale_pos_weight:.2f}")

    # 2. Build the model
    print("Training XGBoost...")
    model = XGBClassifier(
        subsample=args.subsample,
        n_estimators=args.n_estimators,
        min_child_weight=args.min_child_weight,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        colsample_bytree=args.colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )

    # 3. Fit
    model.fit(X_train, y_train)

    # Optional: Evaluate on test set if provided
    if args.test and os.path.exists(os.path.join(args.test, "X_test.csv")):
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
        X_test, y_test = _load_data(args.test, "X_test.csv", "y_test.csv")
        
        # We manually find F1-optimal threshold like our local notebook did to save it
        from sklearn.metrics import precision_recall_curve
        import numpy as np
        
        y_prob = model.predict_proba(X_test)[:, 1]
        precs, recalls, thresholds = precision_recall_curve(y_test, y_prob)
        f1s = 2 * (precs * recalls) / np.clip(precs + recalls, 1e-9, None)
        best_idx = np.argmax(f1s[:-1])
        t_best = thresholds[best_idx]
        
        y_pred = (y_prob >= t_best).astype(int)
        
        print("\n=== Validation Metrics ===")
        print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
        print(f"AUC-ROC:   {roc_auc_score(y_test, y_prob):.4f}")
        print(f"Optimal Threshold: {t_best:.4f}")
        
        # Save threshold alongside model
        with open(os.path.join(args.model_dir, 'threshold.json'), 'w') as f:
            json.dump({'threshold': float(t_best)}, f)

    # 4. Save model
    model_path = os.path.join(args.model_dir, "xgboost-model.joblib")
    joblib.dump(model, model_path)
    print(f"Model successfully saved to {model_path}")
