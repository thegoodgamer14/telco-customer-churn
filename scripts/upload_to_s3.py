import os
import boto3
import uuid
from botocore.exceptions import ClientError

def upload_data():
    session = boto3.Session()
    s3_client = session.client('s3')
    region = session.region_name or 'us-east-1'
    
    # Create a unique bucket name
    bucket_name = f"telco-churn-ml-data-{uuid.uuid4().hex[:8]}"
    print(f"Creating S3 bucket: {bucket_name} in region {region}...")
    
    try:
        if region == 'us-east-1':
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            location = {'LocationConstraint': region}
            s3_client.create_bucket(Bucket=bucket_name, CreateBucketConfiguration=location)
        print(f"Bucket {bucket_name} created successfully!")
    except ClientError as e:
        print(f"Failed to create bucket: {e}")
        return None

    # Upload processed data
    processed_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    files = ['X_train.csv', 'y_train.csv', 'X_test.csv', 'y_test.csv']
    
    print("\nUploading processed data to S3...")
    for filename in files:
        local_path = os.path.join(processed_dir, filename)
        s3_key = f"data/processed/{filename}"
        if os.path.exists(local_path):
            s3_client.upload_file(local_path, bucket_name, s3_key)
            print(f"  Uploaded {filename} -> s3://{bucket_name}/{s3_key}")
        else:
            print(f"  Warning: {local_path} not found!")
            
    # Save the bucket name locally for the notebook to pick up
    bucket_info_file = os.path.join(os.path.dirname(__file__), '..', '.s3_bucket.txt')
    with open(bucket_info_file, 'w') as f:
        f.write(bucket_name)
        
    print(f"\nAll uploads complete! S3 Bucket details saved to {bucket_info_file}")
    
if __name__ == '__main__':
    upload_data()
