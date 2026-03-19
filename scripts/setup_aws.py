import os
import getpass

def setup_aws_credentials():
    print("\n=== AWS Local Credential Setup ===\n")
    print("This script will securely write your AWS keys to ~/.aws/credentials")
    print("These keys are required for the Python boto3 and sagemaker libraries to talk to your AWS account.\n")

    access_key = input("Enter your AWS Access Key ID: ").strip()
    secret_key = getpass.getpass("Enter your AWS Secret Access Key: ").strip()
    region = input("Enter your preferred AWS Region (e.g., us-east-1, us-west-2): ").strip()

    if not region:
        region = "us-east-1"
        print("Defaulting region to us-east-1")

    aws_dir = os.path.expanduser("~/.aws")
    os.makedirs(aws_dir, exist_ok=True)

    cred_path = os.path.join(aws_dir, "credentials")
    with open(cred_path, "w") as f:
        f.write("[default]\n")
        f.write(f"aws_access_key_id = {access_key}\n")
        f.write(f"aws_secret_access_key = {secret_key}\n")

    config_path = os.path.join(aws_dir, "config")
    with open(config_path, "w") as f:
        f.write("[default]\n")
        f.write(f"region = {region}\n")

    os.chmod(cred_path, 0o600)
    os.chmod(config_path, 0o600)

    print(f"\nSuccessfully configured AWS locally!")
    print(f"Credentials saved to: {cred_path}")
    print(f"Config saved to: {config_path}")

if __name__ == "__main__":
    setup_aws_credentials()
