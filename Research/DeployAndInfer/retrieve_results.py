import boto3
import json
import os
from botocore.exceptions import ClientError


def retrieve_results(folder_path: str, input_filename: str, output_filename: str):
    """
    Retrieves inference results from S3 and saves them to a local JSON file,
    associating the LLM output with the original query parameters.
    """
    s3_client = boto3.client("s3")

    input_filepath = os.path.join(folder_path, input_filename)
    output_filepath = os.path.join(folder_path, output_filename)

    # 1. Load the original requests info
    try:
        with open(input_filepath, "r") as f:
            requests_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find input file at {input_filepath}")
        return

    print(f"Found {len(requests_data)} requests. Checking S3 for outputs...")
    results = []

    # 2. Iterate through requests and fetch from S3
    for req in requests_data:
        output_uri = req.get("output_location")

        if not output_uri or not output_uri.startswith("s3://"):
            print(f"Skipping invalid output_location: {output_uri}")
            continue

        # Parse S3 URI (e.g., s3://bucket-name/path/to/key)
        uri_parts = output_uri.replace("s3://", "").split("/", 1)
        bucket = uri_parts[0]
        key = uri_parts[1]

        try:
            # Retrieve the object from S3
            response = s3_client.get_object(Bucket=bucket, Key=key)

            # Read and decode the payload
            payload_bytes = response["Body"].read()
            payload_str = payload_bytes.decode("utf-8")

            # Attempt to parse as JSON (if your model outputs JSON), otherwise store as string
            try:
                llm_output = json.loads(payload_str)
            except json.JSONDecodeError:
                llm_output = payload_str

            # Associate the output with the original request data
            req["llm_output"] = llm_output
            req["status"] = "COMPLETED"

        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "NoSuchKey":
                print(
                    f"Output not yet ready for inference_id: {req.get('inference_id')}"
                )
                req["status"] = "PENDING_OR_FAILED"
                req["llm_output"] = None
            else:
                print(f"S3 Error retrieving {output_uri}: {e}")
                req["status"] = "ERROR"
                req["llm_output"] = None

        results.append(req)

    # 3. Save the consolidated data
    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"\nSuccessfully saved retrieved results to {output_filepath}")


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = "requests_info.json"
    OUTPUT_FILENAME = "retrieved_results.json"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    retrieve_results(FOLDER_PATH, INPUT_FILENAME, OUTPUT_FILENAME)
