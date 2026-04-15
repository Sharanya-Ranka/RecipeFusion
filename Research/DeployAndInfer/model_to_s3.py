import os
import tarfile
import boto3
from huggingface_hub import snapshot_download


def hf_to_s3_tar(model_id, bucket_name, s3_key):
    # 1. Download
    local_path = "model_files"
    snapshot_download(repo_id=model_id, local_dir=local_path)

    # 2. Package
    tar_path = "model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for item in os.listdir(local_path):
            tar.add(os.path.join(local_path, item), arcname=item)

    # 3. Upload
    s3 = boto3.client("s3")
    s3.upload_file(tar_path, bucket_name, s3_key)
    print(f"Uploaded to s3://{bucket_name}/{s3_key}")


# Usage
HF_HUB_TOKEN = "<HUB TOKEN HERE>"
HF_MODEL_ID = "HuggingfaceSharanya/qwen-recipe-mergedv8"
S3_BUCKET = "test-bucket-649768096657"
S3_PREFIX = "models/qwen-recipe-mergedv8/model.tar.gz"

hf_to_s3_tar(HF_MODEL_ID, S3_BUCKET, S3_PREFIX)
