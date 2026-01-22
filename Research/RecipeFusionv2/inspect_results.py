import json
import os


RESULTS_FOLDER = DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Results"
INPUT_FILE = os.path.join(RESULTS_FOLDER, "qwen_recipe_v4_responses_2048.json")

with open(INPUT_FILE, "r") as fp:
    results = json.load(fp)


breakpoint()
