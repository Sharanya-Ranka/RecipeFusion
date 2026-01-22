import ijson
import sys
import random


def extract_small_subset(file_path, num_items=100, ids=None):
    """
    Parses a large JSON file (expected to be a list of objects) using ijson,
    extracting a subset of keys for a limited number of items.

    The function stops parsing after reaching 'num_items'.

    Args:
        file_path (str): The path to the JSON file.
        num_items (int): The maximum number of items to extract. Defaults to 100.

    Returns:
        list: A list of dictionaries, each containing the requested subset of keys.
    """

    # Define the set of keys we want to keep from each data item
    KEYS_TO_KEEP = {
        "ingredients",
        "quantity",
        "unit",
        "instructions",
        "url",
        "id",
        "title",
    }

    extracted_items = []
    current_item = {}
    current_key = None

    print(f"**Starting extraction from {file_path}. Target items: {num_items}**")

    try:
        # Open the file in binary read mode ('rb') as required by ijson
        with open(file_path, "rb") as f:

            # Use ijson.items() to stream the elements *within* the top-level list.
            # Since the data structure shows the actual items are inside a global array [],
            # the prefix 'item' will target each object in that array.
            #
            items_stream = ijson.items(f, "item")

            for item in items_stream:
                if ids == None and len(extracted_items) >= num_items:
                    print(
                        f"--- Reached target of {num_items} items. Stopping parser. ---"
                    )
                    break  # Stop iteration once the limit is reached

                # Create a new dictionary containing only the required keys
                subset_item = {k: v for k, v in item.items() if k in KEYS_TO_KEEP}

                extracted_items.append(subset_item)

                if len(extracted_items) % 10 == 0:
                    print(f"Extracted {len(extracted_items)} items...")

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}", file=sys.stderr)
        return []
    except Exception as e:
        print(f"An error occurred during parsing: {e}", file=sys.stderr)
        return []

    return extracted_items


def save_summary_all(file_path, output_file):
    # Define the set of keys we want to keep from each data item
    KEYS_TO_KEEP = {
        # "ingredients",
        # "quantity",
        # "unit",
        # "instructions",
        # "url",
        "id",
        "title",
    }

    extracted_items = []
    current_item = {}
    current_key = None

    print(f"**Starting extraction from {file_path}")

    # Open the file in binary read mode ('rb') as required by ijson
    with open(file_path, "rb") as f:

        # Use ijson.items() to stream the elements *within* the top-level list.
        # Since the data structure shows the actual items are inside a global array [],
        # the prefix 'item' will target each object in that array.
        #
        items_stream = ijson.items(f, "item")

        for item in items_stream:
            # Create a new dictionary containing only the required keys
            subset_item = {k: v for k, v in item.items() if k in KEYS_TO_KEEP}

            extracted_items.append(subset_item)

            if len(extracted_items) % 1000 == 0:
                print(f"Extracted {len(extracted_items)} items...")

    return extracted_items


def get_random_selection(extracted_items, num_items=100):
    items = [it["id"] for it in extracted_items]
    random_selection = random.sample(items, num_items)

    return random_selection


# --- Example Usage ---
# 1. Create a dummy large JSON file (to ensure the script runs)
import json

# 2. Run the analysis
file_to_analyze = "recipes_with_nutritional_info.json"
subset_file = "recipes_summary_all.json"
# schema = get_json_structure(file_to_analyze)
_ = save_summary_all(file_to_analyze, subset_file)
