import os
import joblib
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

# Global paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'aws')
DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
ASSETS_DIR = os.path.join(BASE_DIR, 'assets')

# Plot styling
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10

def _load_resources():
    print(f"Loading data from {DATA_DIR}...")
    X_test = pd.read_csv(os.path.join(DATA_DIR, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).values.ravel()
    
    print(f"Loading model from {MODELS_DIR}...")
    model = joblib.load(os.path.join(MODELS_DIR, 'xgboost-model.joblib'))
    
    try:
        with open(os.path.join(MODELS_DIR, 'threshold.json'), 'r') as f:
            threshold = json.load(f)['threshold']
    except FileNotFoundError:
        print("Warning: threshold.json not found, using default 0.5")
        threshold = 0.5
        
    return X_test, y_test, model, threshold

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                cbar=False, annot_kws={'size': 14})
    plt.title('Confusion Matrix', fontsize=16, pad=15)
    plt.ylabel('Actual Churn', fontsize=12)
    plt.xlabel('Predicted Churn', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_roc_curve(y_true, y_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=14)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_pr_curve(y_true, y_prob, save_path, optimal_threshold):
    precs, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * (precs * recalls) / np.clip(precs + recalls, 1e-9, None)
    
    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, precs[:-1], 'b-', label='Precision')
    plt.plot(thresholds, recalls[:-1], 'g-', label='Recall')
    plt.plot(thresholds, f1s[:-1], 'r-', label='F1 Score')
    plt.axvline(x=optimal_threshold, color='k', linestyle=':', label=f'Optimal Threshold ({optimal_threshold:.2f})')
    
    plt.xlabel('Probability Threshold', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Precision-Recall-F1 vs Threshold', fontsize=14)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_feature_importance(model, feature_names, save_path, top_n=15):
    # Determine which API the model uses to extract feature importances
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'get_score'):
        score = model.get_score(importance_type='weight')
        importances = [score.get(f, 0) for f in feature_names]
    else:
        print("Model does not expose feature importances.")
        return

    # Create dataframe
    df_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=True)  # Sort ascending for hbar
    
    # Take top N
    df_imp = df_imp.tail(top_n)

    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x='Importance', y='Feature', data=df_imp, palette='viridis')
    plt.title(f'Top {top_n} Most Important Features', fontsize=16, pad=15)
    plt.xlabel('Relative Importance (Gain)', fontsize=12)
    plt.ylabel('')
    
    # Remove x-axis tick labels if they're raw weights to keep it clean
    ax.set_xticks([])
    
    # Add values on bars
    for i, p in enumerate(ax.patches):
        width = p.get_width()
        ax.text(width + (df_imp['Importance'].max() * 0.01), 
                p.get_y() + p.get_height() / 2,
                f'{width:.3f}', 
                ha="left", va="center", fontsize=9)
        
    sns.despine(bottom=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    
    X_test, y_test, model, threshold = _load_resources()
    
    print("\nGenerating predictions...")
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    
    print("Exporting Confusion Matrix -> assets/confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred, os.path.join(ASSETS_DIR, 'confusion_matrix.png'))
    
    print("Exporting ROC Curve -> assets/roc_curve.png")
    plot_roc_curve(y_test, y_prob, os.path.join(ASSETS_DIR, 'roc_curve.png'))
    
    print("Exporting PR Curve -> assets/pr_curve.png")
    plot_pr_curve(y_test, y_prob, os.path.join(ASSETS_DIR, 'pr_curve.png'), threshold)
    
    print("Exporting Feature Importance -> assets/feature_importance.png")
    plot_feature_importance(model, X_test.columns.tolist(), os.path.join(ASSETS_DIR, 'feature_importance.png'))
    
    print("\nVisualizations successfully generated into the /assets directory!")

if __name__ == '__main__':
    main()
