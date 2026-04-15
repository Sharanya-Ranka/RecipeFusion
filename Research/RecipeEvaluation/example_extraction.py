import re
import json


def extract_recipe_data(text):
    # Define the regex pattern with named groups for each specific field
    pattern = re.compile(
        r"""
        ^\s*Original\sRecipes\s*:\s*(?P<OrigRecipeA>[^\(]+?)\s*\((?P<CuisineA>[^\)]+)\)\s*\+\s*(?P<OrigRecipeB>[^\(]+?)\s*\((?P<CuisineB>[^\)]+)\)\s*
        ^RecipeA:\s*
        (?P<RecipeA_Title>[^\n]+)\s+
        (?P<RecipeA_JSON>.*?)\s*
        ^RecipeB:\s*
        (?P<RecipeB_Title>[^\n]+)\s+
        (?P<RecipeB_JSON>.*?)\s*
        ^Fusion\sStrategy:\s*
        (?P<Fusion_Strategy>.*?)\s*
        ^Fusion\sExplanation:\s*
        (?P<Fusion_Explanation>.*?)\s*
        ^RecipeFusion:\s*
        (?P<RecipeFusion_Title>[^\n]+)\s+
        (?P<RecipeFusion_JSON>.*)
    """,
        re.DOTALL | re.MULTILINE | re.VERBOSE,
    )

    # Search the text
    match = pattern.search(text)

    if match:
        # Extract the groups and strip any lingering whitespace/newlines
        extracted_data = {
            key: value.strip() for key, value in match.groupdict().items()
        }
        return extracted_data
    else:
        return None


# --- Example Usage ---
sample_output = """
Original Recipes : Spicy Tacos(Mexican) + Sushi Rolls(Japanese)

RecipeA:
Spicy Tacos
{"ingredients": ["taco shells", "beef"], "time": "20m"}

RecipeB:
Sushi Rolls
{"ingredients": ["rice", "seaweed", "fish"], "time": "40m"}

Fusion Strategy:
Combine the spicy ground beef with sushi rice and wrap it in seaweed.

Fusion Explanation:
This creates a handheld sushi experience with a spicy Mexican flavor profile.

RecipeFusion:
Spicy Beef Sushi Tacos
{"ingredients": ["seaweed", "sushi rice", "spicy beef"], "time": "30m"}
"""

result = extract_recipe_data(sample_output)

if result:
    print("--- Successfully Extracted ---")
    for k, v in result.items():
        print(f"{k}: {v}")
else:
    print("No match found. Please check the text format.")
