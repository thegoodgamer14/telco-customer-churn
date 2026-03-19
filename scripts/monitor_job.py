import boto3
import time
import os
import tarfile

def main():
    client = boto3.client('sagemaker')
    s3 = boto3.client('s3')

    jobs = client.list_training_jobs(SortBy='CreationTime', SortOrder='Descending', MaxResults=1)
    if not jobs['TrainingJobSummaries']:
        print("No training jobs found.")
        return
        
    job_name = jobs['TrainingJobSummaries'][0]['TrainingJobName']
    print(f"Monitoring SageMaker Job: {job_name}")

    while True:
        desc = client.describe_training_job(TrainingJobName=job_name)
        status = desc['TrainingJobStatus']
        print(f"[{time.strftime('%H:%M:%S')}] Status: {status}", flush=True)
        
        if status in ['Completed', 'Failed', 'Stopped']:
            break
        time.sleep(15)

    if status == 'Completed':
        print("Job successful! Downloading model artifact...")
        model_uri = desc['ModelArtifacts']['S3ModelArtifacts']
        model_bucket = model_uri.split('/')[2]
        model_key = '/'.join(model_uri.split('/')[3:])
        
        os.makedirs('../models/aws', exist_ok=True)
        local_tar = '../models/aws/model.tar.gz'
        
        s3.download_file(model_bucket, model_key, local_tar)
        print(f"Downloaded to {local_tar}")
        
        print("Extracting...")
        with tarfile.open(local_tar, 'r:gz') as tar:
            tar.extractall(path='../models/aws/')
            
        print("DONE! Files extracted:", os.listdir('../models/aws/'))
    else:
        print(f"Job ended with status {status}")
        if 'FailureReason' in desc:
            print(f"Reason: {desc['FailureReason']}")

if __name__ == '__main__':
    main()
