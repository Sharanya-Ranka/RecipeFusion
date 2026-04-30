import json
import re
import os


def get_failed_requests(log_file, jsonl_files, output_file, folder_path):
    # Set to store unique failed keys for fast O(1) lookup
    failed_keys = set()

    # Regex to match: 'custom_id': 'value' OR "key": "value"
    # Handles both single and double quotes, and varying whitespace
    key_pattern = re.compile(r"['\"](?:custom_id|key)['\"]\s*:\s*['\"]([^'\"]+)['\"]")

    print(f"Parsing log file: {log_file}...")
    try:
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                match = key_pattern.search(line)
                if match:
                    # Group 1 contains the actual string value of the key
                    failed_keys.add(match.group(1))
    except FileNotFoundError:
        print(f"Error: Log file {log_file} not found.")
        return

    print(f"Found {len(failed_keys)} unique failed keys.")
    if not failed_keys:
        print("No failed keys found. Exiting.")
        return

    print(f"Scanning original JSONL requests and writing to: {output_file}...")
    matched_count = 0

    # Open the output file in write mode
    with open(output_file, "w", encoding="utf-8") as out_f:
        # Iterate through the list of provided JSONL file paths
        for jsonl_filename in jsonl_files:
            jsonl_path = os.path.join(folder_path, jsonl_filename)
            try:
                with open(jsonl_path, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            # Parse the line as a JSON object
                            req_obj = json.loads(line)

                            # Extract the identifier (checking both 'custom_id' and 'key')
                            req_key = req_obj.get("custom_id") or req_obj.get("key")

                            # If the key matches our failed set, write the EXACT original line
                            if req_key in failed_keys:
                                out_f.write(line + "\n")
                                matched_count += 1

                        except json.JSONDecodeError:
                            print(
                                f"Warning: Skipping invalid JSON line in {jsonl_path}"
                            )
            except FileNotFoundError:
                print(f"Warning: JSONL file {jsonl_path} not found. Skipping.")

    print(f"Process complete. Successfully extracted {matched_count} requests.")


# ==========================================
# Dummy Paths and Execution
# ==========================================
if __name__ == "__main__":
    # Dummy paths as requested
    DUMMY_LOG_FILE = "D:\Sharanya Personal\RecipeResearch\heuristic_eval_summarizer.log"

    FOLDER_PATH = "D:\Sharanya Personal\RecipeResearch\Results"
    # Files containing 'gemini25flash'
    GEMINI_JSONL_FILES = [
        "qwen4bbase_evalreq_gemini25flash.jsonl",
        "qwen4bft_evalreq_gemini25flash.jsonl",
        "llama8bbase_evalreq_gemini25flash.jsonl",
        "llama8bft_evalreq_gemini25flash.jsonl",
    ]

    # Files containing 'gpt5mini'
    GPT_JSONL_FILES = [
        "qwen4bft_evalreq_gpt5mini.jsonl",
        "qwen4bbase_evalreq_gpt5mini.jsonl",
        "llama8bbase_evalreq_gpt5mini.jsonl",
        "llama8bft_evalreq_gpt5mini.jsonl",
    ]
    DUMMY_OUTPUT_FILE = r"D:\Sharanya Personal\RecipeResearch\Results\residual_evalreq_gemini25flash.jsonl"

    # Run the function
    get_failed_requests(
        log_file=DUMMY_LOG_FILE,
        jsonl_files=GEMINI_JSONL_FILES,
        output_file=DUMMY_OUTPUT_FILE,
        folder_path=FOLDER_PATH,
    )
