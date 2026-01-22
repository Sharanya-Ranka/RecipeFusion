# from huggingface_hub import HfApi
# import os

# # # 1. Configuration
# HF_TOKEN = "<HF_TOKEN>"  # Replace with your actual access token (Write permission)
# REPO_ID = (
#     "HuggingfaceSharanya/RecipeFusionv2"  # Replace with your namespace and dataset name
# )
# DATA_PATH = "D:\\Sharanya Personal\\RecipeResearch\\Data"
# FILENAME = "fusion_recipes_processed.json"
# LOCAL_FILE_PATH = os.path.join(DATA_PATH, FILENAME)  # The path to your local JSONL file
# PATH_IN_REPO = "fusion_recipes_processed.json"  # The filename it will have on the Hub

# # 2. Initialize the API with your token
# api = HfApi(token=HF_TOKEN)

# # # 3. Create the repository (if it doesn't exist yet)
# # # repo_type="dataset" is crucial here.
# # # private=True keeps it hidden until you are ready.
# # api.create_repo(
# #     repo_id=REPO_ID,
# #     repo_type="dataset",
# #     exist_ok=True,       # Won't fail if repo already exists
# #     private=True
# # )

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


# from huggingface_hub import login
# from datasets import load_dataset

# login(HF_TOKEN)

# dataset = load_dataset(REPO_ID)

# breakpoint()
