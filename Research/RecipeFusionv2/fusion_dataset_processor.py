import os
import json
import random
from typing import List, Dict, Any
import re


def format_recipe(fusion_recipe: Dict[str, Any]) -> str:
    fr_json = json.loads(fusion_recipe["fusion_result"])
    fr_json["fusion_recipe"] = json.dumps(fr_json["recipe"], indent=2)
    result = {**fusion_recipe, **fr_json}
    del result["fusion_result"]
    del result["recipe"]

    return result


def process_recipes(input_path: str, output_path: str):
    """Loads, processes, and saves the annotated recipe pairs."""

    # Load input data
    with open(input_path, "r") as f:
        recipes_data = json.load(f)

    # Process each recipe pair
    processed_recipes = []
    for i, example in enumerate(recipes_data):
        print(f"-> Processing Recipe Pair {i+1}/{len(recipes_data)}...")
        formatted_recipe = format_recipe(example)
        processed_recipes.append(formatted_recipe)

    # Save processed data
    with open(output_path, "w") as f:
        json.dump(processed_recipes, f, indent=2)


def main():
    # Define file paths
    DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Data"
    INPUT_FILE = os.path.join(DATA_FOLDER, "fusion_recipes_vjson.json")
    OUTPUT_FILE = os.path.join(DATA_FOLDER, "fusion_recipes_vjson_processed.json")
    # OUTPUT_FILE_JSONL = os.path.join(DATA_FOLDER, "balanced_recipes_dsl.jsonl")
    random.seed(42)

    process_recipes(INPUT_FILE, OUTPUT_FILE)

    # with open(OUTPUT_FILE, "r") as f:
    #     annotated_recipes = json.load(f)

    # # Save to JSONL
    # with open(OUTPUT_FILE_JSONL, "w") as f:
    #     for entry in annotated_recipes:
    #         f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
