import os
import boto3
import sagemaker
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.inputs import TrainingInput

# Load the S3 bucket we created
try:
    with open('../.s3_bucket.txt', 'r') as f:
        bucket = f.read().strip()
except FileNotFoundError:
    print("Error: Run `python scripts/upload_to_s3.py` first!")
    raise

# Fetch the execution role dynamically (No hardcoded AWS Account IDs!)
iam = boto3.client('iam')
role_name = 'SageMaker-Local-ExecutionRole'
role_arn = iam.get_role(RoleName=role_name)['Role']['Arn']

region = boto3.Session().region_name or 'us-east-1'
sagemaker_session = sagemaker.Session(boto_session=boto3.Session(region_name=region))

print(f"S3 Data Bucket: {bucket}")
print(f"Role ARN:       {role_arn.split(':')[5]} (Account ID hidden)")


s3_train_data = f's3://{bucket}/data/processed/'
s3_test_data  = f's3://{bucket}/data/processed/'
s3_output_location = f's3://{bucket}/models/'

train_input = TrainingInput(s3_train_data, content_type='csv')
test_input  = TrainingInput(s3_test_data, content_type='csv')

print(f"Train channel:  {s3_train_data}")
print(f"Output channel: {s3_output_location}")


# Configure Hyperparameters identical to our best local result
hyperparameters = {
    'max_depth': 3,
    'learning_rate': 0.05,
    'n_estimators': 100,
    'subsample': 0.9,
    'colsample_bytree': 0.7,
    'min_child_weight': 1
}

# Free Tier Safety: ml.m5.xlarge is included in the 50-hour/mo SageMaker Free Tier
aws_xgb = XGBoost(
    entry_point='train.py',
    source_dir='../scripts',
    role=role_arn,
    instance_count=1,
    instance_type='ml.m5.xlarge', 
    framework_version='1.7-1',
    py_version='py3',
    hyperparameters=hyperparameters,
    output_path=s3_output_location,
    sagemaker_session=sagemaker_session
)
print("Estimator defined (ml.m5.xlarge).")


# Train on AWS! (Warning: This step takes 3-5 minutes while the instance boots up)
print("Starting Cloud Training Job...")
aws_xgb.fit({'train': train_input, 'test': test_input})


# Extract the exact S3 URI of the finished model
model_uri = aws_xgb.model_data
print(f"Model saved in S3 at: {model_uri}")

import tarfile

# Download from S3 back to our local /models/ directory
s3 = boto3.client('s3')
model_bucket = model_uri.split('/')[2]
model_key = '/'.join(model_uri.split('/')[3:])
local_tar_path = '../models/aws_model.tar.gz'

print("Downloading model locally...")
os.makedirs('../models/aws/', exist_ok=True)
s3.download_file(model_bucket, model_key, local_tar_path)

# Extract
with tarfile.open(local_tar_path, 'r:gz') as tar:
    tar.extractall(path='../models/aws/')
    
print(f"Extracted to: ../models/aws/")
print("Files:", os.listdir('../models/aws/'))

