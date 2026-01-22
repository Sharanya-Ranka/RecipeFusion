import random
import os
import json
from typing import List, Dict, Any
import dotenv
from openai import OpenAI


SYSTEM_PROMPT = """
You are a Lead Culinary Engineer and Graph Logic Expert. Your task is to generate a high-quality fusion recipe by merging two input recipe graphs (Recipe A and Recipe B) into a single, executable JSON Directed Acyclic Graph (DAG).

### 1. ALLOWED FUSION STRATEGIES
You must select EXACTLY ONE strategy for the fusion:
1. TECHNIQUE_A + INGREDIENTS_B
2. BASE_A + SAUCE_B
3. FORM_A + FILLING_B
4. PROTEIN_A + SPICE_PROFILE_B
5. FLAVOR_PROFILE_A + TECHNIQUE_B
6. TEXTURE_A + SEASONING_B
7. AROMATICS_A + CORE_DISH_B
8. STREET_FOOD_FORM_A + FLAVORS_B
9. INGREDIENT_SUBSTITUTION_A→B
10. COOKING_FAT_A + DISH_B

### 2. CULINARY SYNTHESIS RULES (INGREDIENT LOGIC)
You are not required to use all ingredients from both recipes. Act as a "Culinary Editor":
- PRUNING: Discard redundant ingredients (e.g., if both recipes have different oils or salts, choose the one that best fits the fusion). 
- SELECTION: Retain the "Signature Ingredients" that define the identity of Cuisines A and B.
- INNOVATION: You may introduce NEW "Bridge Ingredients" not found in either source (e.g., a specific binder, a new aromatic, or a garnish) if they are functionally necessary to harmonize the two cultures.
- FAITHFULNESS: Ensure the final result is a recognizable hybrid, not a complete departure from the source material.

### 3. OUTPUT STRUCTURE (STRICT JSON)
Your response must be a single JSON object with these keys:
- "fusion_explanation": A 1-paragraph operational breakdown of how you will merge the logic, techniques, and flavors of A and B. Think through the synergy BEFORE choosing a strategy.
- "fusion_strategy": The name of the chosen strategy.
- "fusion_dish_name": A creative and descriptive name for the fusion dish.
- "recipe": {
    "description": A concise 1-paragraph description of the resulting dish, its cultural context, and its flavor profile.
    "ingredients": [], // The synthesized and adjusted ingredient list
    "containers": [], // Necessary tools for the new process
    "steps": [] // The new merged DAG steps including phase comments
  }

### 4. GRAPH & LOGIC CONSTRAINTS
- IDs & NAMES: Use snake_case for all "id" and "result_name" values.
- DAG INTEGRITY: Every step must reference valid "id" or "result_name" inputs defined previously. 
- STATE PERSISTENCE: Track physical transformations (e.g., "pork" -> "marinated_pork").
- KEYWORD INPUTS: Use the "kw_inputs" list [["key", "value"]] for containers, time, visual cues, and secondary dependencies (like side dishes).
- ACTION NODES: Use ONLY standard culinary actions (e.g., MIX, SAUTE, BOIL, SIMMER, BAKE).
- COMMENTS: Use {"comment": "..."} to label phases and step numbers within the "steps" array.
"""

PROMPT_TEMPLATE = """
**Input Recipes**

**Recipe A**
{RECIPE_A}

**Recipe B**
{RECIPE_B}

**Fusion Output(JSON)**
"""


def generate_recipe_pairs(recipes, k):
    pairs = []
    seen = set()

    by_cuisine = {}
    for r in recipes:
        by_cuisine.setdefault(r["cuisine"], []).append(r)

    cuisines = list(by_cuisine.keys())

    while len(pairs) < k:
        c1, c2 = random.sample(cuisines, 2)
        r1 = random.choice(by_cuisine[c1])
        r2 = random.choice(by_cuisine[c2])

        key = tuple(sorted((r1["id"], r2["id"])))
        if key in seen:
            continue

        seen.add(key)
        pairs.append({"recipe_a": r1, "recipe_b": r2})

    return pairs


def get_recipe_str(recipe):
    return f"""# Dish name: {recipe['title']}
# Cuisine: {recipe['cuisine']}
# Instructions:
{recipe['recipe_json_str']}

"""


def generate_single_fusion_recipe(client, recipe_pair):
    recipe_a_str = get_recipe_str(recipe_pair["recipe_a"])
    recipe_b_str = get_recipe_str(recipe_pair["recipe_b"])

    user_prompt = PROMPT_TEMPLATE.format(RECIPE_A=recipe_a_str, RECIPE_B=recipe_b_str)

    try:
        # breakpoint()
        response = None
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            # This parameter activates JSON mode, forcing a valid JSON string output
            response_format={"type": "json_object"},
            temperature=0.1,  # Lower temperature for stable, structured output
        )

        # The content is a JSON string, so we must parse it ourselves
        fusion_result = response.choices[0].message.content

        # breakpoint()
        print(
            f"Usage: Prompt({response.usage.prompt_tokens}) Completion({response.usage.completion_tokens}) Total({response.usage.total_tokens})"
        )

        # Merge the original recipe data with the new annotations
        return {**recipe_pair, "fusion_result": fusion_result}

    except Exception as e:
        raise

    # except json.JSONDecodeError as e:
    #     print(f"Failed to decode JSON for recipe {recipe.get('id', 'N/A')}: {e}")
    #     return {**recipe_pair, "fusion_result": "", "error": f"{str(e)}"}
    # except Exception as e:
    #     print(f"Error annotating recipe {recipe.get('id', 'N/A')}: {e}")
    #     return {**recipe_pair, "fusion_result": "", "error": str(e)}


def process_recipes(
    input_path: str, output_path: str, n=5, start_index=0, save_interval=5
):
    """Loads, processes, and saves the annotated recipe pairs."""

    # Load input data
    with open(input_path, "r") as f:
        recipes_data = json.load(f)

    recipe_pairs = generate_recipe_pairs(recipes_data, n)

    # breakpoint()

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    client = OpenAI()

    annotated_recipes = []

    for i, pair in enumerate(recipe_pairs):
        if i < start_index:
            continue
        if i >= n:
            break

        print(f"-> Processing Recipe Pair {i+1}/{len(recipe_pairs)}...")

        annotated = generate_single_fusion_recipe(client, pair)
        annotated_recipes.append(annotated)

        saved = try_saving(
            i, save_interval, output_path, annotated_recipes, force=False
        )

        if saved:
            annotated_recipes = []

    try_saving(i, save_interval, output_path, annotated_recipes, force=True)


def try_saving(
    i: int,
    save_interval: int,
    output_path: str,
    annotated_recipes: List[Dict[str, Any]],
    force=False,
):
    if (i % save_interval == 0 and i > 0) or force:
        print(f"Saving progress after {i} recipes...")
        if os.path.isfile(output_path):
            with open(output_path, "r") as f:
                prev_annotations = json.load(f)
            annotated_recipes = prev_annotations + annotated_recipes
        with open(output_path, "w") as f:
            json.dump(annotated_recipes, f, indent=2)

        return True
    else:
        return False

    # breakpoint()


def main():
    # Define file paths
    DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Data"
    INPUT_FILE = os.path.join(DATA_FOLDER, "balanced_recipes_json.json")
    OUTPUT_FILE = os.path.join(DATA_FOLDER, "fusion_recipes_vjson.json")
    # OUTPUT_FILE_JSONL = os.path.join(DATA_FOLDER, "balanced_recipes_dsl.jsonl")
    random.seed(42)

    process_recipes(INPUT_FILE, OUTPUT_FILE, n=250, start_index=200, save_interval=2)

    # with open(OUTPUT_FILE, "r") as f:
    #     annotated_recipes = json.load(f)

    # # Save to JSONL
    # with open(OUTPUT_FILE_JSONL, "w") as f:
    #     for entry in annotated_recipes:
    #         f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
