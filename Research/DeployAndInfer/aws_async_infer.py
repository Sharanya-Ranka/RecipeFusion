import boto3
import json
import uuid
import os


def process_inference_batch(folder_path, input_filename, output_filename):
    # 1. Setup clients
    s3_client = boto3.client("s3")
    sm_runtime = boto3.client("sagemaker-runtime")

    bucket = "test-bucket-649768096657"
    endpoint_name = "llama-8b-async"

    # Path setup
    input_path = os.path.join(folder_path, input_filename)
    output_path = os.path.join(folder_path, output_filename)

    # Load requests from JSON
    # Assuming the JSON is a list of objects: [{"cuisine1": "...", "cuisine2": "..."}, ...]
    with open(input_path, "r") as f:
        requests_data = json.load(f)

    system_message = "You are a Fusion Chef. You follow a 4-step process: 1. Generate a classic recipe for Cuisine A. 2. Generate a classic recipe for Cuisine B. 3. Identify a Fusion Strategy and Explanation. 4. Create the final Fusion Recipe."

    results_log = []

    print(f"Starting inference for {len(requests_data)} requests...")

    for item in requests_data:
        cuisine1 = item.get("cuisine1")
        cuisine2 = item.get("cuisine2")

        # Prepare the payload
        user_prompt = f"Create a fusion of {cuisine1} and {cuisine2}"
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ]

        payload = {
            "messages": messages,
            "parameters": {
                "max_new_tokens": 10000,
                "temperature": 0.7,
                "top_p": 0.9,
            },
        }

        # S3 Setup
        request_id = str(uuid.uuid4())
        input_key = f"async-requests/input/{request_id}.json"
        input_location = f"s3://{bucket}/{input_key}"

        # Upload to S3
        payload_bytes = json.dumps(payload).encode("utf-8")
        s3_client.put_object(
            Bucket=bucket,
            Key=input_key,
            Body=payload_bytes,
            ContentType="application/json",
        )

        # Invoke Endpoint
        response = sm_runtime.invoke_endpoint_async(
            EndpointName=endpoint_name,
            InputLocation=input_location,
            ContentType="application/json",
        )

        # Store the mapping
        results_log.append(
            {
                "cuisine1": cuisine1,
                "cuisine2": cuisine2,
                "inference_id": response["InferenceId"],
                "output_location": response["OutputLocation"],
                "input_s3_location": input_location,
            }
        )

        print(f"Dispatched: {cuisine1} + {cuisine2} -> ID: {response['InferenceId']}")

    # Save the mapping results to a new JSON file
    with open(output_path, "w") as f:
        json.dump(results_log, f, indent=4)

    print(f"\nBatch processing complete. Mapping saved to: {output_path}")


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = "requests_raw.json"
    OUTPUT_FILENAME = "requests_info_llama8b.json"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    process_inference_batch(FOLDER_PATH, INPUT_FILENAME, OUTPUT_FILENAME)
