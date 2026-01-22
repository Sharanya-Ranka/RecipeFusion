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


def get_json_structure(file_path):
    """
    Analyzes the structure of a large JSON file using a streaming parser (ijson).

    Args:
        file_path (str): The path to the JSON file.

    Returns:
        dict: A dictionary representing the structure of the JSON file.
    """
    structure = {}
    path_counts = {}

    print(f"**Analyzing file: {file_path}**")

    try:
        # Open the file and pass the file handle to ijson
        with open(file_path, "rb") as f:
            # ijson.parse() yields (prefix, event, value) tuples
            # prefix: The path to the current item (e.g., 'data.item.key')
            # event: The type of token (e.g., 'start_map', 'string', 'number')
            # value: The value (if the event is 'string', 'number', etc.)
            # events = ijson.parse(f)
            recipe_items = ijson.items(f, "item")
            count_recipes = 0
            for i, recipe in enumerate(recipe_items):
                count_recipes += 1
                # print(recipe)
                # # print(json.dumps(recipe, indent=2))
                # if i >= 5:
                #     break

            print(f"Number of recipes: {count_recipes}")

            # for i, (prefix, event, value) in enumerate(events):
            #     print(f"DEBUG: prefix={prefix}, event={event}, value={value}")
            #     if i > 200:
            #         print("DEBUG: Stopping after 200 events for brevity...")
            #         break
            # # 1. Track Counts for Lists and Dictionaries
            # # We use the prefix to track the path and count items in lists/maps
            # path_counts[prefix] = path_counts.get(prefix, 0) + 1

            # # 2. Build the Structure Representation
            # # Split the path into parts
            # path_parts = prefix.split(".")
            # current_level = structure

            # # Iterate through the path parts to navigate/create the structure dictionary
            # for i, part in enumerate(path_parts):
            #     # For list items, ijson uses 'item' as the key.
            #     # We will standardize this to the path up to 'item' to represent the list structure.
            #     if part == "item":
            #         # The full path to the list itself is the prefix of the 'item'
            #         list_path = ".".join(path_parts[:i])

            #         # Use a standard key (e.g., '[LIST_ITEM]') to represent the structure of all items
            #         # in that specific list (list_path).
            #         if "[LIST_ITEM]" not in current_level:
            #             current_level["[LIST_ITEM]"] = {}
            #         current_level = current_level["[LIST_ITEM]"]
            #         break  # Stop traversing path parts, move to next event

            #     # For a dictionary key (e.g., 'data.key_name'), the key_name is the path part.
            #     elif part:  # part is a dictionary key
            #         if part not in current_level:
            #             current_level[part] = {}  # Initialize the key structure
            #         current_level = current_level[part]

            # # 3. Capture Value Type
            # # When we encounter a terminal value (string, number, boolean, null)
            # if event in (
            #     "string",
            #     "number",
            #     "boolean",
            #     "null",
            #     "start_array",
            #     "start_map",
            # ):
            #     # The prefix for the terminal value includes its key (e.g., 'data.key_name')
            #     # We set the value type on the structure dictionary at the final key.
            #     final_path_parts = prefix.split(".")
            #     final_key = final_path_parts[-1]
            #     parent_path = ".".join(final_path_parts[:-1])

            #     # Get the correct 'current_level' to apply the type to
            #     temp_level = structure
            #     for part in final_path_parts[:-1]:
            #         if part == "item":
            #             temp_level = temp_level["[LIST_ITEM]"]
            #         else:
            #             temp_level = temp_level[part]

            #     # Standardize the type name (e.g., 'start_map' -> 'object')
            #     if event == "string":
            #         data_type = "string"
            #     elif event == "number":
            #         data_type = "number"
            #     elif event == "boolean":
            #         data_type = "boolean"
            #     elif event == "null":
            #         data_type = "null"
            #     elif event == "start_array":
            #         # For an array, we represent its structure by its child key '[LIST_ITEM]'
            #         # and will overwrite this type later if we see an actual item.
            #         # This line is primarily for empty arrays.
            #         data_type = "array (Items: 0)"
            #     elif event == "start_map":
            #         # For a map, we represent its structure by its child keys
            #         data_type = "object"
            #     else:
            #         continue  # Skip other events (end_map, end_array, etc.)

            #     # This is where we update the type *unless* it's a map/array that has children
            #     if (
            #         (event not in ("start_array", "start_map"))
            #         or (event == "start_array" and prefix not in path_counts)
            #         or (event == "start_map" and prefix not in path_counts)
            #     ):

            #         if final_key == "item":
            #             # This is a list item's actual value, apply type to [LIST_ITEM]
            #             parent_path_parts = parent_path.split(".")
            #             parent_level = structure
            #             for part in parent_path_parts:
            #                 if part == "item":
            #                     parent_level = parent_level["[LIST_ITEM]"]
            #                 else:
            #                     parent_level = parent_level[part]
            #             parent_level["[TYPE]"] = data_type
            #         else:
            #             # This is a dictionary key's actual value
            #             temp_level[final_key]["[TYPE]"] = data_type

            #     # 4. Final Count Aggregation and Injection
            #     # This section calculates the size of lists and dictionaries.
            #     if event == "end_array" and parent_path:
            #         list_count = path_counts.get(parent_path, 0)

            #         # Navigate back to the list's parent to inject the count
            #         parent_path_parts = parent_path.split(".")
            #         list_key = parent_path_parts[-1]

            #         list_parent_level = structure
            #         for part in parent_path_parts[:-1]:
            #             if part == "item":
            #                 list_parent_level = list_parent_level["[LIST_ITEM]"]
            #             else:
            #                 list_parent_level = list_parent_level[part]

            #         # Inject the count into the structure
            #         # The *value* of the list-representing dictionary becomes a string describing the array
            #         list_parent_level[list_key][
            #             "[TYPE]"
            #         ] = f"array (Items: {list_count})"

            #         # If the list has no items, remove the empty [LIST_ITEM] placeholder
            #         if (
            #             list_count == 0
            #             and "[LIST_ITEM]" in list_parent_level[list_key]
            #         ):
            #             del list_parent_level[list_key]["[LIST_ITEM]"]

            #     elif event == "end_map" and prefix:
            #         # For dictionaries, we can count the number of key-value pairs
            #         map_count = path_counts.get(prefix, 0)

            #         # Navigate back to the map's parent to inject the count
            #         map_path_parts = prefix.split(".")
            #         map_key = map_path_parts[-1]

            #         map_parent_level = structure
            #         for part in map_path_parts[:-1]:
            #             if part == "item":
            #                 map_parent_level = map_parent_level["[LIST_ITEM]"]
            #             else:
            #                 map_parent_level = map_parent_level[part]

            #         # Inject the count into the structure
            #         map_parent_level[map_key][
            #             "[TYPE]"
            #         ] = f"object (Keys: {map_count})"

            #         # Remove the temporary initialization, if no keys were found
            #         # This should usually be handled by 'start_map' but for safety:
            #         if map_count == 0 and not map_parent_level[map_key]:
            #             map_parent_level[map_key]["[TYPE]"] = "object (Keys: 0)"

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}", file=sys.stderr)
        return {"Error": "File Not Found"}
    except Exception as e:
        raise
        # print(f"An error occurred during parsing: {e}", file=sys.stderr)
        # return {"Error": f"Parsing failed: {e}"}

    return structure


def print_structure(structure, indent=0):
    """Recursively prints the structure in a human-readable format."""
    # Use blockquote for visual separation
    for key, value in structure.items():
        if key == "[TYPE]":
            # This is a terminal value type (string, number, array count, object count)
            print(f"{'  ' * indent}├── {value}")
        elif key == "[LIST_ITEM]":
            # This represents the structure of an item within a list
            print(f"{'  ' * indent}└── [LIST_ITEM] Structure:")
            print_structure(value, indent + 1)
        elif isinstance(value, dict):
            # This is a dictionary key
            print(f"{'  ' * indent}├── **{key}**")
            print_structure(value, indent + 1)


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

    # # Save the extracted items to the output file
    # with open(output_file, "w") as f:
    #     json.dump(extracted_items, f, indent=2)

    return extracted_items


def get_random_selection(extracted_items, num_items=100):
    items = [it["id"] for it in extracted_items]
    random_selection = random.sample(items, num_items)

    # print(f"Random selection")
    # print(json.dumps(random_selection, indent=2))

    return random_selection


# --- Example Usage ---
# 1. Create a dummy large JSON file (to ensure the script runs)
import json

# print("\nCreating a dummy_large_file.json for demonstration...")
# dummy_data = {
#     "api_version": "1.2",
#     "metadata": {
#         "status": "success",
#         "record_count": 100000,
#         "empty_list": [],
#         "null_value": None,
#     },
#     "results": [
#         {"id": 1, "name": "Object A", "tags": ["alpha", "beta"], "data_value": 12.34},
#         {"id": 2, "name": "Object B", "tags": ["gamma", "delta"], "data_value": 56.78},
#     ],
# }

# Write a moderately sized file (can be much larger in reality)
# with open("dummy_large_file.json", "w") as f:
#     json.dump(dummy_data, f, indent=2)

# 2. Run the analysis
file_to_analyze = "recipes_with_nutritional_info.json"
subset_file = "recipes_summary_all.json"
# schema = get_json_structure(file_to_analyze)
_ = save_summary_all(file_to_analyze, subset_file)
# 2. Run Extraction
# extracted_list = extract_small_subset(file_to_analyze, num_items=100)

# with open(subset_file, "w") as f:
#     json.dump(extracted_list, f, indent=2)

# # 3. Print the Result
# print("\n" + "=" * 50)
# print("**Extracted JSON Structure (Schema)**")
# print("=" * 50)
# print_structure(schema)

# You can also return the raw structure dictionary
# print("\n--- Raw Structure Dictionary ---")
# print(json.dumps(schema, indent=2))
