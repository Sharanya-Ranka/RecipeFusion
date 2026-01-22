import json
import requests
import os
import boto3

from botocore.config import Config

# strict configuration to prevent silent retries
config = Config(read_timeout=900, connect_timeout=900, retries={"max_attempts": 0})

lm_client = boto3.client("lambda", region_name="us-east-1")


def process_evals(input_file, output_file, lambda_function_name, start_index=0, n=None):
    """
    Reads questions from input_file, hits lambda_url, and saves results to output_file.
    Saves progress after every single item.
    """

    # 1. Load Input Data
    with open(input_file, "r") as f:
        data = json.load(f)

    # 2. Determine Processing Range
    total_items = len(data)
    if n is None:
        n = total_items - start_index
    end_index = min(n, total_items)

    print(f"Starting process: indices {start_index} to {end_index}...")

    # Load existing results if we are appending, otherwise start fresh
    # (Here we start fresh list for simplicity, as per 'concise' request)
    results = []

    # 3. Iterate and Process
    for i in range(start_index, end_index):
        item = data[i]

        payload = {"body": {"input_data": item}}

        try:
            # Send Request (Adjust payload key if your Lambda expects specific wrapper)
            response = lm_client.invoke(
                FunctionName=lambda_function_name,
                Payload=json.dumps(payload),
            )
            streaming_body = response["Payload"]
            response_body = json.loads(streaming_body.read().decode("utf-8"))["body"]

        except Exception as e:
            print(f"Error at index {i}: {e}")
            response_body = {"error": str(e)}

        # Construct Output Object
        output_entry = {
            "original_input": item,
            "lambda_response": response_body,
        }
        results.append(output_entry)

        # 4. Save One by One
        # We dump the entire updated list to ensure valid JSON syntax
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"Saved response {i}")


# --- Usage ---
if __name__ == "__main__":
    RESULTS_FOLDER = DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Results"
    INPUT_FILE = os.path.join(RESULTS_FOLDER, "evaluate_questions.json")
    MODEL_NAME = "qwen_recipe_v4"  # Example
    OUTPUT_FILE = os.path.join(RESULTS_FOLDER, f"{MODEL_NAME}_responses.json")
    LAMBDA_FUNCTION_NAME = "recipeapp-inferenceserver-infer"

    process_evals(
        input_file=INPUT_FILE,
        output_file=OUTPUT_FILE,
        lambda_function_name=LAMBDA_FUNCTION_NAME,
        start_index=0,
        n=10,  # Process 10 items starting at index 0
    )
