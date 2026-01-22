import json
import argparse
import os

# 1. VERBOSE PROMPT (Use this if using the model Zero-Shot without training)
VERBOSE_PROMPT = """You are an expert Chef and Python Programmer. Convert the recipe into a functional "Cooking Graph" using strictly these rules:
1. Define ALL Ingredients: Var = Ingredient(amount=X, unit="Y", name="Z")
2. Define ALL Containers: Var = Container(name="Description")
3. Nest prep steps: Fry(Marinate(Chop(Meat)))
4. Reuse variables for split resources.
5. Allowed Actions: Chop, Mix, Saute, Fry, Bake, Boil, Simmer, Garnish, Plate...
Output ONLY python code."""

# 2. MINIMAL PROMPT (Use this for Fine-Tuning)
# The model learns the syntax from the examples, saving tokens.
MINIMAL_PROMPT = """You are an expert Chef and Python Programmer. 
Convert the recipe request into a functional Cooking Graph using the ChefCode DSL. 
Ensure all implicit ingredients/containers are defined and the execution flow is linear."""


def format_user_query(annotations):
    cuisine = ", ".join(annotations.get("cuisine", [])) or "General"
    flavors = ", ".join(annotations.get("flavor_profile", [])) or "Any"
    textures = ", ".join(annotations.get("texture", [])) or "Any"

    return f"""Generate a unique recipe with these qualities:
- Cuisine: {cuisine}
- Flavor: {flavors}
- Texture: {textures}"""


def convert_to_harmony(input_file, output_file, use_minimal=True):
    # Select the prompt strategy
    system_content = MINIMAL_PROMPT if use_minimal else VERBOSE_PROMPT

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(
            f"Processing {len(data)} recipes with {'MINIMAL' if use_minimal else 'VERBOSE'} prompt..."
        )

        with open(output_file, "w", encoding="utf-8") as f_out:
            for entry in data:
                if "annotations" not in entry or "instructions_dsl" not in entry:
                    continue

                message_object = {
                    "messages": [
                        {"role": "system", "content": system_content},
                        {
                            "role": "user",
                            "content": format_user_query(entry["annotations"]),
                        },
                        {"role": "assistant", "content": entry["instructions_dsl"]},
                    ]
                }
                # breakpoint()
                f_out.write(json.dumps(message_object) + "\n")

        print(f"Done! Saved to {output_file}")

    except Exception as e:
        print(f"Error: {e}")


def main():
    # --- HARDCODED PATHS (For Research/Testing) ---
    FOLDER_PATH = "Data/"
    input_file = os.path.join(
        FOLDER_PATH, "recipes_dsl.json"
    )  # Change this to your actual input file name
    output_file = os.path.join(
        FOLDER_PATH, "recipes_dsl_chat_format.jsonl"
    )  # Change this to your desired output name

    # Set to True for Fine-Tuning (Short prompt)
    # Set to False for Zero-Shot/Testing (Long grammar prompt)
    USE_MINIMAL_PROMPT = True

    print(f"--- STARTING CONVERSION ---")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    print(f"Prompt Mode: {'MINIMAL' if USE_MINIMAL_PROMPT else 'VERBOSE'}")

    convert_to_harmony(input_file, output_file, use_minimal=USE_MINIMAL_PROMPT)
