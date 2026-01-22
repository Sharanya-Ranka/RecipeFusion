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
# --- 1. DEFINE INGREDIENTS ---
# Explicit Inputs
Pork = Ingredient(amount=2, unit="lb", name="Pork Loin")
PineappleJuice = Ingredient(amount=2, unit="cup", name="Pineapple Juice")
PineappleChunks = Ingredient(amount=2, unit="cup", name="Pineapple Chunks")
SoySauce = Ingredient(amount=3, unit="tbsp", name="Soy Sauce")
BrownSugar = Ingredient(amount=5, unit="tbsp", name="Brown Sugar")

# Implicit Inputs (Found in instructions)
Oil = Ingredient(amount=1, unit="tbsp", name="Cooking Oil")
Salt = Ingredient(amount="to taste", unit="", name="Salt")
Pepper = Ingredient(amount="to taste", unit="", name="Pepper")
Rice = Ingredient(amount=1, unit="serving", name="Jasmine Rice")


# --- 2. PREPARATION PHASE ---
# Step 1: Create the Marinade Mixture
# This node will have two outgoing edges (one to Marinate, one to Simmer)
MarinadeBase = Mix(PineappleJuice, BrownSugar, SoySauce)

# Step 2: Prep the Meat
# We nest Chop() inside Marinate() for efficiency
MarinatedPork = Marinate(
    Chop(Pork, size="2 inch cubes"), 
    liquid=MarinadeBase, 
    time="1-3 hours"
)


# --- 3. COOKING PHASE ---
# Step 4: Fry the pork (Note: We use the 'oil' parameter)
# "Remove pork from marinade" is implicit here—we are frying the output of Marinate()
SearedPork = Fry(
    MarinatedPork, 
    oil=Oil, 
    time="3-5 min", 
    visual_cue="light brown"
)

# Step 5: Simmering everything together
# Notice we reuse 'MarinadeBase' here! This perfectly captures "Pour in remaining mixture"
StewBase = Simmer(
    Mix(SearedPork, MarinadeBase, PineappleChunks),
    time="10-15 min"
)


# --- 4. FINISHING ---
# Step 6: Seasoning
SeasonedStew = Mix(StewBase, Salt, Pepper)

# Step 7: Final Plating
FinalDish = Serve(SeasonedStew, side=Rice)
"""

SYSTEM_PROMPT = """
You are an expert Chef and Python Programmer. 
Your task is to design an authentic recipe for the requested dish and represent it as a functional "Cooking Graph" using the strict Python DSL rules defined below.

### 1. DEFINITIONS (Top of File)
- **Ingredients:** You must infer and define ALL necessary ingredients for the dish.
  - Syntax: `Var = Ingredient(amount=X, unit="Y", name="Z")`
- **Containers:** You must infer and define all necessary cookware/tools.
  - Syntax: `Var = Container(name="Description")`

### 2. LOGIC & SYNTAX
- **Nesting:** Nest simple prep steps inside cooking steps to reduce clutter.
  - *Example:* `Fry(Marinate(Chop(Meat), liquid=Sauce), oil=Oil)`
- **Variable Reuse (Splitting):** If a resource is split (e.g., "reserve half the sauce"), REUSE the original variable in multiple downstream steps.
- **Containers as Params:** Pass containers ONLY as keyword arguments, never as inputs.
  - *Example:* `Bake(Dough, container=Sheet, time="20m")`
- **Parameters:** Capture metadata (time, temp, visual cues) as kwargs.
- **DAG Flow:** Linear execution. Define variables before use. Use descriptive variable names (e.g., `SearedPork`, `ThickenedSauce`).

### 3. ALLOWED ACTIONS (Use ONLY these functions)
# Preparation:
Chop, Slice, Dice, Mince, Grate, Crush, Peel, Trim, Blend, Puree, Mash, Whisk, Beat, Fold, Soak, Marinate, Rest, Dry
# Composition:
Mix, Season, Coat, Layer, Fill, Stuff, Emulsify, Dissolve
# Cooking (Heat):
Saute, Fry, DeepFry, StirFry, Boil, Simmer, Poach, Steam, Bake, Roast, Broil, Toast, Grill, Char, Smoke
# Cold/Preservation:
Chill, Refrigerate, Freeze, Thaw, Cool
# Finishing:
Garnish, Glaze, Brush, Drizzle, Dust, Plate, Serve
# Structural:
Place, Transfer, Spread, Line, Cover, Store, Remove, Drain, Reserve

### EXAMPLE USAGE:
{{EXAMPLE_TEXT}}

### OUTPUT FORMAT:
Output ONLY the python code block. No markdown.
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
            # response_format={"type": "json_object"},
            temperature=0.1,  # Lower temperature for stable, structured output
        )

        # The content is a JSON string, so we must parse it ourselves
        recipe_dsl_string = response.choices[0].message.content

        # breakpoint()

        # Merge the original recipe data with the new annotations
        return {**recipe, "instructions_dsl": recipe_dsl_string}

    # except Exception as e:
    #     raise

    except json.JSONDecodeError as e:
        print(f"Failed to decode JSON for recipe {recipe.get('id', 'N/A')}: {e}")
        return {**recipe, "instructions_dsl": "", "error": f"{str(e)}"}
    except Exception as e:
        print(f"Error annotating recipe {recipe.get('id', 'N/A')}: {e}")
        return {**recipe, "instructions_dsl": "", "error": str(e)}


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
    DATA_FOLDER = "Data"
    INPUT_FILE = os.path.join(DATA_FOLDER, "balanced_recipes_dataset.json")
    OUTPUT_FILE = os.path.join(DATA_FOLDER, "balanced_recipes_dsl.json")
    OUTPUT_FILE_JSONL = os.path.join(DATA_FOLDER, "balanced_recipes_dsl.jsonl")

    # process_recipes(INPUT_FILE, OUTPUT_FILE, n=502, start_index=100, save_interval=5)

    with open(OUTPUT_FILE, "r") as f:
        annotated_recipes = json.load(f)

    # Save to JSONL
    with open(OUTPUT_FILE_JSONL, "w") as f:
        for entry in annotated_recipes:
            f.write(json.dumps(entry) + "\n")
