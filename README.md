# Telco Customer Churn Prediction

Predicting customer churn for a telecommunications company using machine learning. Built natively with scikit-learn and XGBoost, and deployed securely for headless training on AWS SageMaker.

## Dataset

Telco Customer Churn dataset ([check out the dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/)) - 7,043 customers with 21 initial features covering demographics, account info, and service subscriptions. 

Through advanced feature engineering, the dataset has been expanded to 44 high-signal features including custom personas like `IsHighRisk`, `LongTermLoyalty`, and continuous ratios like `PriceSensitivity`.

## Project Structure

```
.
├── data/
│   ├── Telco-Customer-Churn.csv   # Raw dataset
│   └── processed/                 # Engineered features (train/test splits)
├── notebooks/
│   ├── 01_eda.ipynb                     # Exploratory data analysis
│   ├── 02_modeling.ipynb                # Initial model training
│   ├── 03_optimization.ipynb            # Advanced ensemble & threshold tuning
│   └── 04_aws_sagemaker_training.ipynb  # Cloud orchestration
├── scripts/
│   ├── preprocessing.py           # Feature engineering pipeline
│   ├── setup_aws.py               # Secure CLI credentials configurator
│   ├── upload_to_s3.py            # Automated bucket & data deployment
│   ├── train.py                   # Headless XGBoost script for SageMaker
│   └── monitor_job.py             # Cloud training monitor & artifact downloader
├── models/
│   ├── best_churn_model.joblib    # Best local model
│   └── aws/                       # Models retrieved from S3
├── requirements.txt               # Dependencies
└── README.md
```

## Setup

```bash
python -m venv telco-churn-env
source telco-churn-env/bin/activate
pip install -r requirements.txt
```

To regenerate the processed features:
```bash
python scripts/preprocessing.py
```

## Cloud Training (AWS SageMaker)

This project strictly adheres to AWS Free Tier limitations. The cloud training pipeline features:
1. **Zero Billing**: Enforces the `ml.m5.xlarge` instance type, qualifying for the 50-hour AWS SageMaker Free Tier.
2. **Security**: Dynamically retrieves Execution Role ARNs to avoid hardcoding Account IDs into scripts.

To run the pipeline on your own AWS Account:
1. Configure credentials: `python scripts/setup_aws.py`
2. Upload data to S3: `python scripts/upload_to_s3.py`
3. Execute `notebooks/04_aws_sagemaker_training.ipynb`

## Final Results

The final model focuses on maximizing the F1 score using an optimized probability threshold, reducing false positives while capturing maximum churners.

- **F1 Score**: 0.6488
- **Precision**: 0.5964
- **Recall**: 0.7112
- **AUC-ROC**: 0.8474

### Model Insights

**1. Feature Importance**  
The model leverages our newly engineered features. Notice how `IsHighRisk`, `ContractRisk`, and `ServiceAdoptionRate` dominate the decision tree:  
![Feature Importance](assets/feature_importance.png)

**2. Precision-Recall Tradeoff**  
Instead of an arbitrary 0.5 threshold, we use the F1-optimized threshold (0.45) to perfectly balance precision and recall:  
![Precision Recall Curve](assets/pr_curve.png)

**3. Confusion Matrix & ROC**  
![Confusion Matrix](assets/confusion_matrix.png) ![ROC Curve](assets/roc_curve.png)

## Tech Stack

- **Data Engineering**: pandas, numpy, scikit-learn, imbalanced-learn, matplotlib, seaborn
- **Modeling**: XGBoost, LightGBM, CatBoost
- **Cloud Infrastructure**: AWS SageMaker, Amazon S3, boto3
