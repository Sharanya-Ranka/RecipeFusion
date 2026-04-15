import json
import boto3
import os
import re

import re

# Pre-compiled patterns as global variables for performance
# Note the use of re.DOTALL to allow '.' to match newline characters
PATTERNS = {
    "org_info": re.compile(
        r"Original Recipes\s*:\s*(?P<dish_a>.*?)\s*\((?P<cuisine_a>.*?)\)\s*\+\s*(?P<dish_b>.*?)\s*\((?P<cuisine_b>.*?)\)",
        re.DOTALL,
    ),
    "recipe_a": re.compile(
        r"RecipeA:\s*\n(?P<dish_a_header>.*?)\n(?P<recipe_a_body>.*?)RecipeB:",
        re.DOTALL,
    ),
    "recipe_b": re.compile(
        r"RecipeB:\s*\n(?P<dish_b_header>.*?)\n(?P<recipe_b_body>.*?)Fusion Strategy:",
        re.DOTALL,
    ),
    "fusion_strategy": re.compile(
        r"Fusion Strategy:\n(?P<strategy>.*?)\nFusion Explanation:", re.DOTALL
    ),
    "fusion_explanation": re.compile(
        r"Fusion Explanation:\n(?P<explanation>.*?)RecipeFusion:", re.DOTALL
    ),
    "recipe_fusion": re.compile(
        r"RecipeFusion:\n(?P<dish_fusion>.*?)\n(?P<recipe_fusion_body>.*)", re.DOTALL
    ),
}


def extract_fusion_data(fusion_string):
    """
    Extracts recipe and fusion data from a structured string using pre-compiled regex.
    Returns a dictionary of all captured groups.
    """
    extracted_data = {}

    for key, pattern in PATTERNS.items():
        match = pattern.search(fusion_string)
        if match:
            # .groupdict() merges all named groups (?P<name>...) into the dictionary
            extracted_data.update(match.groupdict())

    # Cleaning: Strip leading/trailing whitespace from all captured strings
    return {k: v.strip() for k, v in extracted_data.items()}


def format_response(response):
    resp_str = response["fusion_recipe"]
    fusion_formulation = extract_fusion_data(resp_str)

    return {**response, "fusion_formulation": fusion_formulation}


RESULTS_FOLDER = r"D:\Sharanya Personal\RecipeResearch\Results"
# Configuration
INPUT_JSON = os.path.join(RESULTS_FOLDER, "fusion_results.json")

OUTPUT_JSON = os.path.join(RESULTS_FOLDER, "fusion_results_formatted.json")
# os.makedirs(OUTPUT_JSON, exist_ok=True)


# 1. Load the list of requests
with open(INPUT_JSON, "r") as f:
    responses = json.load(f)

formatted_responses = list(map(lambda resp: format_response(resp), responses))


with open(OUTPUT_JSON, "w") as f:
    json.dump(formatted_responses, f, indent=2)
