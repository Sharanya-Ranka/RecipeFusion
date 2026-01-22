import json
import boto3
import os

RESULTS_FOLDER = r"D:\Sharanya Personal\RecipeResearch\Results"
# Configuration
INPUT_JSON = os.path.join(RESULTS_FOLDER, "requests_info.json")

OUTPUT_JSON = os.path.join(RESULTS_FOLDER, "responses.json")
# os.makedirs(OUTPUT_JSON, exist_ok=True)

s3 = boto3.client("s3")


# 1. Load the list of requests
with open(INPUT_JSON, "r") as f:
    requests = json.load(f)

responses = []

for req in requests:
    # 2. Extract Bucket and Key from "s3://bucket/path/to/object"
    uri = req["output_path"]
    parts = uri.replace("s3://", "").split("/", 1)
    bucket, key = parts[0], parts[1]

    # 3. Retrieve response from S3
    # print(f"Fetching: {req['InferenceId']}")
    obj = s3.get_object(Bucket=bucket, Key=key)
    payload = obj["Body"].read().decode("utf-8")
    response = json.loads(payload)["choices"][0]["message"]["content"]

    responses.append({**req, "response": response})


with open(OUTPUT_JSON, "w") as f:
    json.dump(responses, f, indent=2)
