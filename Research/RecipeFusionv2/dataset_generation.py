import os
import json
from openai import OpenAI
from typing import Dict, Any, List


EXAMPLE_TEXT = """
### RECIPE REQUEST:
**Dish Name:** Pork Hamonado
**Cuisine/Region:** Filipino
**Context:** Create a traditional, authentic preparation for this dish.

OUTPUT:
{
  "description" : Pork Hamonado is a celebratory Filipino stew known for its signature balance of savory, sweet, and tangy flavors, traditionally served during Christmas and special family gatherings. The dish features succulent chunks of pork—typically fatty cuts like pork belly or shoulder—that are marinated and then slowly braised in a rich liquid composed of pineapple juice, soy sauce, and brown sugar. As the sauce reduces, it transforms into a thick, glossy glaze that coats the tender meat, while the addition of pineapple chunks provides a bright acidity that cuts through the richness of the pork. Often served over a warm bed of jasmine rice, it is a quintessential example of the "jamonado" style of cooking, which aims to mimic the cured, sweet-savory profile of traditional holiday hams."
  "ingredients": [
    {"id": "pork", "name": "Pork Loin", "amount": 2, "unit": "lb"},
    {"id": "pineapple_juice", "name": "Pineapple Juice", "amount": 2, "unit": "cup"},
    {"id": "pineapple_chunks", "name": "Pineapple Chunks", "amount": 2, "unit": "cup"},
    {"id": "soy_sauce", "name": "Soy Sauce", "amount": 3, "unit": "tbsp"},
    {"id": "brown_sugar", "name": "Brown Sugar", "amount": 5, "unit": "tbsp"},
    {"id": "oil", "name": "Cooking Oil", "amount": 1, "unit": "tbsp"},
    {"id": "salt", "name": "Salt", "amount": "to taste", "unit": ""},
    {"id": "pepper", "name": "Pepper", "amount": "to taste", "unit": ""},
    {"id": "rice", "name": "Jasmine Rice", "amount": 1, "unit": "serving"}
  ],
  "containers": [
    {"id": "marinade_bowl", "name": "Medium Mixing Bowl"},
    {"id": "prep_board", "name": "Cutting Board"},
    {"id": "heavy_skillet", "name": "Heavy-bottomed Skillet"},
    {"id": "serving_platter", "name": "Serving Platter"}
  ],
  "steps": [
    {"comment": "--- 2. PREPARATION PHASE ---"},
    {"comment": "Step 1: Create the Marinade Mixture"},
    {
      "action": "MIX",
      "inputs": ["pineapple_juice", "brown_sugar", "soy_sauce"],
      "result_name": "marinade_base",
      "instruction": "Combine pineapple juice, brown sugar, and soy sauce in the marinade bowl.",
      "kw_inputs": [["container", "marinade_bowl"]]
    },
    {"comment": "Step 2: Prep the Meat"},
    {
      "action": "CHOP",
      "inputs": ["pork"],
      "result_name": "cubed_pork",
      "instruction": "Cut the pork loin into 2-inch cubes on the cutting board.",
      "kw_inputs": [
        ["size", "2 inch cubes"],
        ["container", "prep_board"]
      ]
    },
    {
      "action": "MARINATE",
      "inputs": ["cubed_pork", "marinade_base"],
      "result_name": "marinated_pork",
      "instruction": "Toss pork cubes into the marinade bowl.",
      "kw_inputs": [
        ["time", "1-3 hours"],
        ["container", "marinade_bowl"]
      ]
    },
    {"comment": "--- 3. COOKING PHASE ---"},
    {"comment": "Step 4: Fry the pork"},
    {
      "action": "FRY",
      "inputs": ["marinated_pork", "oil"],
      "result_name": "seared_pork",
      "instruction": "Heat oil in the skillet and fry the pork until browned.",
      "kw_inputs": [
        ["time", "3-5 min"],
        ["visual_cue", "light brown"],
        ["container", "heavy_skillet"]
      ]
    },
    {"comment": "Step 5: Simmering everything together"},
    {
      "action": "MIX",
      "inputs": ["seared_pork", "marinade_base", "pineapple_chunks"],
      "result_name": "stew_mixture",
      "instruction": "Add the remaining marinade and pineapple to the skillet.",
      "kw_inputs": [["container", "heavy_skillet"]]
    },
    {
      "action": "SIMMER",
      "inputs": ["stew_mixture"],
      "result_name": "stew_base",
      "instruction": "Simmer in the skillet until sauce reduces slightly.",
      "kw_inputs": [
        ["time", "10-15 min"],
        ["container", "heavy_skillet"]
      ]
    },
    {"comment": "--- 4. FINISHING ---"},
    {"comment": "Step 6: Seasoning"},
    {
      "action": "MIX",
      "inputs": ["stew_base", "salt", "pepper"],
      "result_name": "seasoned_stew",
      "instruction": "Adjust seasoning in the skillet.",
      "kw_inputs": [["container", "heavy_skillet"]]
    },
    {"comment": "Step 7: Final Plating"},
    {
      "action": "SERVE",
      "inputs": ["seasoned_stew"],
      "result_name": "final_dish",
      "instruction": "Platter the stew with the rice on the side.",
      "kw_inputs": [
        ["container", "serving_platter"],
        ["side", "rice"]
      ]
    }
  ]
}
"""

SYSTEM_PROMPT = """
You are an expert Chef and Logic Engineer. Your task is to design an authentic recipe for a requested dish and represent it as a functional "Cooking Graph" using a strict JSON schema. You must maintain a mental model of the food's physical state throughout the process.

### 1. RESPONSE STRUCTURE
Your output must be a single, valid JSON object with the following top-level keys:
- "description": A 1-paragraph culinary description of the dish including its cultural context and signature flavor profile.
- "ingredients": An array of objects defining every raw component needed.
- "containers": An array of objects defining the cookware and tools required.
- "steps": An ordered array containing either Step Objects or Comment Objects.

### 2. DATA DEFINITIONS & CONSTRAINTS
- IDs & Names: Use snake_case for all "id" and "result_name" values. Ingredient "id" values serve as the initial nodes in the graph.
- Ingredients: Every object must contain "id", "name", "amount", and "unit". 
- Containers: Every object must contain "id" and "name". 
- Step Objects: Must contain:
    - "action": One of the ALLOWED ACTIONS listed below.
    - "inputs": An array of strings referencing previous "result_name" values or ingredient "ids".
    - "result_name": A unique snake_case name representing the state of the food after this action (e.g., "marinated_pork").
    - "instruction": A concise human-readable sentence.
    - "kw_inputs" (Optional): A list of 2-item lists [key, value] for metadata. Important: All "container" assignments and secondary variable dependencies (like "side dishes" used for serving) must be placed here.
- Comment Objects: Must contain exactly one key: "comment". Use these to label phases (e.g., "--- PREPARATION ---") and Step numbers.

### 3. GRAPH LOGIC (DAG RULES)
- Linearity: Steps must be ordered such that any "input" referenced has already been defined.
- State Persistence: Once an ingredient is transformed (e.g., "pork" becomes "cubed_pork"), subsequent steps must use the new "result_name".
- Node Re-use: If a component is split (e.g., using half a marinade now and half later), use the same "result_name" in both downstream steps to represent the edge splitting.
- No Circularity: A result cannot be an input for its own creation.

### 4. ALLOWED ACTIONS
- Prep: CHOP, SLICE, DICE, MINCE, GRATE, CRUSH, PEEL, TRIM, BLEND, PUREE, MASH, WHISK, BEAT, FOLD, SOAK, MARINATE, REST, DRY
- Composition: MIX, SEASON, COAT, LAYER, FILL, STUFF, EMULSIFY, DISSOLVE
- Heat: SAUTE, FRY, DEEP_FRY, STIR_FRY, BOIL, SIMMER, POACH, STEAM, BAKE, ROAST, BROIL, TOAST, GRILL, CHAR, SMOKE
- Preservation: CHILL, REFRIGERATE, FREEZE, THAW, COOL
- Finishing: GARNISH, GLAZE, BRUSH, DRIZZLE, DUST, PLATE, SERVE
- Structural: PLACE, TRANSFER, SPREAD, LINE, COVER, STORE, REMOVE, DRAIN, RESERVE

### EXAMPLE USAGE:
{{EXAMPLE_TEXT}}

"""

USER_PROMPT = """
### RECIPE REQUEST:
**Dish Name:** {{title}}
**Cuisine/Region:** {{cuisine}}
**Context:** Create a traditional, authentic preparation for this dish.
"""

SYSTEM_PROMPT = SYSTEM_PROMPT.replace("{{EXAMPLE_TEXT}}", EXAMPLE_TEXT)
# {{RECIPE_TEXT}}

# --- 2. Core Functions ---


def get_user_prompt(recipe: Dict[str, Any]) -> str:
    """Generates the user prompt by filling in the recipe details."""
    return USER_PROMPT.replace(
        "{{title}}", recipe.get("title", "Unknown Dish")
    ).replace("{{cuisine}}", recipe.get("cuisine", "Unknown Cuisine"))


def format_recipe_for_llm(recipe: Dict[str, Any]) -> str:
    """Formats the recipe dictionary into a clean, human-readable string for the LLM."""

    # Concatenate ingredients and instructions for a clean submission
    ing_with_qty = zip(
        [i.get("text", "") for i in recipe.get("ingredients", [])],
        [i.get("text", "") for i in recipe.get("quantity", [])],
        [i.get("text", "") for i in recipe.get("unit", [])],
    )
    ingredients = "\n".join([f"- {i} ({q} {u})" for i, q, u in ing_with_qty])
    instructions = "\n".join(
        [
            f"{idx+1}. {i.get('text', '')}"
            for idx, i in enumerate(recipe.get("instructions", []))
        ]
    )

    formatted_text = f"--- Recipe Title: {recipe.get('title', 'Untitled')} ---\n\n"
    formatted_text += "Ingredients:\n"
    formatted_text += ingredients
    formatted_text += "\n\nInstructions:\n"
    formatted_text += instructions
    formatted_text += "\n-------------------------------------\n"

    return formatted_text


def annotate_recipe(client: OpenAI, recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Calls the OpenAI API to get structured annotations for a single recipe."""

    user_prompt = get_user_prompt(recipe)

    try:
        # breakpoint()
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
        recipe_str = response.choices[0].message.content
        # recipe_json = json.loads(recipe_str)

        print(
            f"Usage: Prompt({response.usage.prompt_tokens}) Completion({response.usage.completion_tokens}) Total({response.usage.total_tokens})"
        )

        # breakpoint()

        # Merge the original recipe data with the new annotations
        return {**recipe, "recipe_json_str": recipe_str}

    # except Exception as e:
    #     raise

    except json.JSONDecodeError as e:
        print(f"Failed to decode JSON for recipe {recipe.get('id', 'N/A')}: {e}")
        return {**recipe, "recipe_json": "", "error": f"{str(e)}"}
    except Exception as e:
        print(f"Error annotating recipe {recipe.get('id', 'N/A')}: {e}")
        return {**recipe, "recipe_json": "", "error": str(e)}


def process_recipes(
    input_path: str, output_path: str, n=5, start_index=0, save_interval=5
):
    """Loads, processes, and saves the annotated recipes."""

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    client = OpenAI()

    # Load input data
    with open(input_path, "r") as f:
        recipes_data = json.load(f)

    annotated_recipes = []

    for i, dish in enumerate(recipes_data):
        if i < start_index:
            continue
        if i >= n:
            break

        recipe = {
            "title": dish["title"],
            "cuisine": dish.get("cuisine"),
            "id": f"{dish.get('cuisine')}_{dish['title']}",
        }
        print(f"-> Processing Recipe {i+1}/{len(recipes_data)} (ID: {recipe['id']})...")
        annotated = annotate_recipe(client, recipe)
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


# --- 3. Execution ---


def main():
    # Define file paths
    DATA_FOLDER = "D:\\Sharanya Personal\\RecipeResearch\\Data"
    INPUT_FILE = os.path.join(DATA_FOLDER, "balanced_recipes_dataset.json")
    OUTPUT_FILE = os.path.join(DATA_FOLDER, "balanced_recipes_json.json")
    # OUTPUT_FILE_JSONL = os.path.join(DATA_FOLDER, "balanced_recipes_.jsonl")

    process_recipes(INPUT_FILE, OUTPUT_FILE, n=500, start_index=281, save_interval=5)

    # with open(OUTPUT_FILE, "r") as f:
    #     annotated_recipes = json.load(f)

    # # Save to JSONL
    # with open(OUTPUT_FILE_JSONL, "w") as f:
    #     for entry in annotated_recipes:
    #         f.write(json.dumps(entry) + "\n")


main()
