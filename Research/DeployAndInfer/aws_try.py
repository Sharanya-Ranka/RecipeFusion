import boto3
from botocore.config import Config

# # This will work for 12 hours before needing a fresh 'aws sso login' or similar
# session = boto3.Session(profile_name="local-use")
# sm_client = session.client("sagemaker")

# response = sm_client.list_models()
# print(response["Models"])

# breakpoint()

# Use the 'dev-user' profile we just created
session = boto3.Session(profile_name="dev-user")
sts = session.client("sts")

# This will now succeed because an IAM User is making the call
response = sts.assume_role(
    RoleArn="arn:aws:iam::649768096657:role/local-use",
    RoleSessionName="SageMakerSession",
)

print("Role assumed successfully!")
