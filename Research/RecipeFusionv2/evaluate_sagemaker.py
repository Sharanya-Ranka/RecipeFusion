import json
import requests
import os
import boto3

from botocore.config import Config

# strict configuration to prevent silent retries
config = Config(read_timeout=900, connect_timeout=900, retries={"max_attempts": 0})

# lm_client = boto3.client("lambda", region_name="us-east-1")


ENDPOINT_NAME = "qwen-4b-model"
REGION = "us-east-2"

# We use the 'runtime' client, not the standard sagemaker client
sm_runtime = boto3.client("sagemaker-runtime", region_name=REGION, config=config)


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

        cuisine1, cuisine2 = item.split(",")

        # System message for the assistant
        system_message = """You are a Fusion Chef. You follow a 4-step process: 1. Generate a classic recipe for Cuisine A. 2. Generate a classic recipe for Cuisine B. 3. Identify a Fusion Strategy and Explanation. 4. Create the final Fusion Recipe."""

        # User prompt that combines the user query and the schema
        user_prompt = """Create a fusion of {cuisine1} and {cuisine2}""".format(
            cuisine1=cuisine1, cuisine2=cuisine2
        )

        if not item:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "No input_data provided"}),
            }

        # 2. Format payload for LMI/vLLM
        # This matches the "Predict" structure we discussed
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ]

        payload = {
            "messages": messages,
            "max_tokens": 9900,
            "temperature": 0.7,
            "top_p": 0.9,
        }

        # 3. Call SageMaker
        response = sm_runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps(payload),
        )

        # 4. Parse Response
        result_bytes = response["Body"].read()
        result_json = json.loads(result_bytes)

        # Construct Output Object
        output_entry = {
            "original_input": item,
            "lambda_response": result_json,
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
