import os
import json
from openai import OpenAI
from typing import Dict, Any, List

# --- 1. Define the Expected JSON Schema Example ---
# This is crucial: we tell the LLM exactly what format to use.
JSON_SCHEMA_EXAMPLE = """
{
  "thinking": "The reasoning for the assigned tags (e.g., this is 'Sweet' because of honey and fruit, and 'Non-Thermal' because it's only assembly).",
  "flavor_profile": [
    "Sweet",
    "Acidic/Sour"
  ],
  "texture": "Creamy/Rich",
  "technique": "Non-Thermal/Chemical",
  "architecture": "Layered/Stacked"
}
"""

SYSTEM_PROMPT = """
You are a food analysis assistant.
Given a recipe’s title, ingredients, and instructions, infer its:

- flavor_profile (e.g., sweet, savory, spicy, sour, bitter, salty, umami)
- cuisine (e.g., Indian, Mexican, Mediterranean, Chinese, Fusion, etc.)
- texture (e.g., crispy, creamy, chewy, liquid, crunchy, soft, etc.)

Rules:
- Each field may contain multiple values.
- You are not limited to the example labels above; choose the most appropriate terms.
- Base your inference on ingredients, techniques, and overall dish context.

Output only valid JSON in the following format:

{
  "rationale": "Brief explanation (1–2 sentences) for why these tags were chosen.",
  "flavor_profile": ["..."],
  "cuisine": ["..."],
  "texture": ["..."]
}

Be concise and avoid unnecessary verbosity.

RECIPE TO ANNOTATE IS GIVEN BELOW
"""

# --- 2. Core Functions ---


def format_recipe_for_llm(recipe: Dict[str, Any]) -> str:
    """Formats the recipe dictionary into a clean, human-readable string for the LLM."""

    # Concatenate ingredients and instructions for a clean submission
    ingredients = "\n".join(
        [f"- {i.get('text', '')}" for i in recipe.get("ingredients", [])]
    )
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

    recipe_text = format_recipe_for_llm(recipe)

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": recipe_text},
            ],
            # This parameter activates JSON mode, forcing a valid JSON string output
            response_format={"type": "json_object"},
            temperature=0.1,  # Lower temperature for stable, structured output
        )

        # The content is a JSON string, so we must parse it ourselves
        annotation_json_string = response.choices[0].message.content
        annotation = json.loads(annotation_json_string)

        # Merge the original recipe data with the new annotations
        return {**recipe, "annotations": annotation}

    except json.JSONDecodeError as e:
        print(f"Failed to decode JSON for recipe {recipe.get('id', 'N/A')}: {e}")
        return {**recipe, "annotations": {"error": f"JSON Decode Failure: {e}"}}
    except Exception as e:
        print(f"Error annotating recipe {recipe.get('id', 'N/A')}: {e}")
        return {**recipe, "annotations": {"error": str(e)}}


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

    for i, recipe in enumerate(recipes_data):
        if i < start_index:
            continue
        if i >= n:
            break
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

    # # Save the results
    # if os.path.isfile(output_path):
    #     with open(output_path, "r") as f:
    #         prev_annotations = json.load(f)
    #     annotated_recipes = prev_annotations + annotated_recipes

    # with open(output_path, "w") as f:
    #     json.dump(annotated_recipes, f, indent=2)

    print(f"\n--- Processing Complete ---")
    print(f"Total recipes processed: {len(annotated_recipes)}")
    print(f"Results saved to: {output_path}")


# --- 3. Execution ---

if __name__ == "__main__":
    # Define file paths
    INPUT_FILE = "recipes_summary.json"
    OUTPUT_FILE = "recipes_annotated.json"

    # # --- DUMMY INPUT FILE CREATION (For demonstration) ---
    # dummy_input: List[Dict[str, Any]] = [
    #     {
    #         "id": "000095fc1d",
    #         "ingredients": [
    #             {"text": "yogurt, greek, plain, nonfat"},
    #             {"text": "strawberries, raw"},
    #             {"text": "cereals ready-to-eat, granola, homemade"},
    #         ],
    #         "instructions": [{"text": "Layer all ingredients in a serving dish."}],
    #         "title": "Yogurt Parfaits",
    #     },
    #     {
    #         "id": "000005a8ce",
    #         "ingredients": [
    #             {"text": "chicken, boneless, skinless breasts"},
    #             {"text": "rice, white, uncooked"},
    #             {"text": "soy sauce"},
    #             {"text": "honey"},
    #             {"text": "sesame oil"},
    #             {"text": "ginger, ground"},
    #         ],
    #         "instructions": [
    #             {
    #                 "text": "Preheat oven to 375°F. Place chicken in a baking dish. Mix soy sauce, honey, sesame oil, and ginger. Pour over chicken. Bake for 30 minutes. Serve over rice."
    #             }
    #         ],
    #         "title": "Honey-Glazed Baked Chicken and Rice",
    #     },
    # ]
    # with open(INPUT_FILE, "w") as f:
    #     json.dump(dummy_input, f, indent=2)
    # # --- END DUMMY CREATION ---

    # To run this script:
    # 1. Set your OPENAI_API_KEY environment variable.
    # 2. Uncomment the line below.
    process_recipes(INPUT_FILE, OUTPUT_FILE, n=2000, start_index=500, save_interval=100)

    print(
        "\nScript prepared successfully for plain JSON mode. Please set your OPENAI_API_KEY and uncomment the 'process_recipes' function call to run it."
    )
