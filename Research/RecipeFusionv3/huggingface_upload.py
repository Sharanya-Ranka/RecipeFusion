import json
import random


def split_fusion_recipes(input_file, test_percent=0.2, seed=42):
    """
    Splits a JSONL file into train and test sets based on specific criteria.

    Args:
        input_file (str): Path to the source .jsonl file.
        test_percent (float): Decimal percentage (0 to 1) of non-French recipes
                              to move to the test set.
        seed (int): Random seed for reproducibility.
    """
    random.seed(seed)

    french_test_set = []
    others = []

    # 1. Read and Categorize
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)

            # Check if either cuisine field mentions "French"
            # Adjust the key names if the casing or logic differs
            c1 = str(data.get("cuisine_a", "")).lower()
            c2 = str(data.get("cuisine_b", "")).lower()

            if "french" in c1 or "french" in c2:
                french_test_set.append(data)
            else:
                others.append(data)

    # 2. Shuffle and Split the "Others"
    random.shuffle(others)
    split_idx = int(len(others) * test_percent)

    test_others = others[:split_idx]
    train_set = others[split_idx:]

    # Combine French recipes with the x% of others
    test_set = french_test_set + test_others

    # 3. Save the files
    def save_jsonl(data_list, filename):
        with open(filename, "w", encoding="utf-8") as f:
            for entry in data_list:
                f.write(json.dumps(entry) + "\n")

    save_jsonl(
        train_set,
        r"D:\Sharanya Personal\RecipeResearch\Datav3\fusion_results_train.jsonl",
    )
    save_jsonl(
        test_set,
        r"D:\Sharanya Personal\RecipeResearch\Datav3\fusion_results_test.jsonl",
    )

    print(f"Split complete!")
    print(f"Train size: {len(train_set)}")
    print(
        f"Test size: {len(test_set)} ({len(french_test_set)} French + {len(test_others)} others)"
    )


# # Usage: 5% of non-French recipes go to test
# split_fusion_recipes(
#     r"D:\Sharanya Personal\RecipeResearch\Datav3\fusion_results.jsonl",
#     test_percent=0.05,
# )


from huggingface_hub import HfApi
import os

# # 1. Configuration
HF_TOKEN = "TOKEN_HERE"  # Replace with your actual access token (Write permission)
REPO_ID = (
    "HuggingfaceSharanya/RecipeFusionv4"  # Replace with your namespace and dataset name
)
DATA_PATH = "D:\\Sharanya Personal\\RecipeResearch\\Datav3"
FILENAME = "fusion_results.jsonl"
LOCAL_FILE_PATH = os.path.join(DATA_PATH, FILENAME)  # The path to your local JSONL file
PATH_IN_REPO = "fusion_recipes.jsonl"  # The filename it will have on the Hub

# # 2. Initialize the API with your token
# api = HfApi(token=HF_TOKEN)

# # 4. Upload the raw file
# print(f"Uploading {LOCAL_FILE_PATH} to {REPO_ID}...")
# api.upload_file(
#     path_or_fileobj=LOCAL_FILE_PATH,
#     path_in_repo=PATH_IN_REPO,
#     repo_id=REPO_ID,
#     repo_type="dataset",
# )

# print("Upload complete!")
# print(f"View your dataset at: https://huggingface.co/datasets/{REPO_ID}")


# from datasets import load_dataset

# # Define which local files correspond to which split
# data_files = {
#     "train": r"D:\Sharanya Personal\RecipeResearch\Datav3\fusion_results_train.jsonl",
#     "test": r"D:\Sharanya Personal\RecipeResearch\Datav3\fusion_results_test.jsonl",
# }

# # Load the files
# dataset = load_dataset("json", data_files=data_files)

# # Upload
# dataset.push_to_hub(REPO_ID, token=HF_TOKEN)

from huggingface_hub import login
from datasets import load_dataset

login(HF_TOKEN)

dataset = load_dataset(REPO_ID)

breakpoint()
