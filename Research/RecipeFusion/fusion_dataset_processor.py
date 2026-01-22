import os
import json
import random
from typing import List, Dict, Any
import re


def format_fusion_recipe(fusion_recipe: Dict[str, Any]) -> str:
    fusion_result = fusion_recipe.get("fusion_result", "")

    mo = re.match(
        r"Fusion Strategy:\s*\n?(?:\d\. )?(.*?)\n\nFusion Explanation:\s*\n(.*?)\n\nFusion Recipe DSL:\s*\n(.*?)#\s*End of Recipe\s*\n#\s*---+",
        fusion_result,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # re.search(r"Fusion Strategy:\s*\n(?:\d\. )?(.*?)\n\nFusion Explanation:\s*\n(.*?)\n\nFusion Recipe DSL:\s*\n(.*?)#\s*End of Recipe", fusion_result,flags=re.DOTALL | re.IGNORECASE)

    dish_name = ""
    if not mo:
        breakpoint()
    if mo:
        print("Matched fusion recipe format.")
        dish_name_mo = re.search(
            r"Dish name:\s*(.*?)\n", mo.group(3), flags=re.IGNORECASE
        )
        if not dish_name_mo:
            print("Dish name not found in fusion recipe DSL.")
            breakpoint()
        else:
            dish_name = dish_name_mo.group(1).strip()
        # breakpoint()

    fusion_structured = {
        "fusion_strategy": mo.group(1).strip() if mo else "",
        "fusion_explanation": mo.group(2).strip() if mo else "",
        "fusion_recipe_dsl": mo.group(3).strip() if mo else "",
        "dish_name": dish_name,
    }

    return {**fusion_recipe, **fusion_structured}


def process_recipes(input_path: str, output_path: str):
    """Loads, processes, and saves the annotated recipe pairs."""

    # Load input data
    with open(input_path, "r") as f:
        recipes_data = json.load(f)

    # Process each recipe pair
    processed_recipes = []
    for i, pair in enumerate(recipes_data):
        print(f"-> Processing Recipe Pair {i+1}/{len(recipes_data)}...")
        formatted_recipe = format_fusion_recipe(pair)
        processed_recipes.append(formatted_recipe)

    # Save processed data
    with open(output_path, "w") as f:
        json.dump(processed_recipes, f, indent=2)


def main():
    # Define file paths
    DATA_FOLDER = "../../Data"
    INPUT_FILE = os.path.join(DATA_FOLDER, "fusion_recipes.json")
    OUTPUT_FILE = os.path.join(DATA_FOLDER, "fusion_recipes_processed.json")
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
