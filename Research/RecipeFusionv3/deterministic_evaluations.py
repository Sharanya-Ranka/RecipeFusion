import json
import os
import networkx as nx
import re


class RecipeOutputFormatValidator:
    """
    Eval Component x: Format Validation.
    Checks if the output is valid output.
    """

    """
    The model is expected to produce output in the following format

    Original Recipes : <RecipeA>(<CuisineA>) + <RecipeB>(<CuisineB>)

    RecipeA:
    <RecipeA>
    <RecipeJSONA>

    RecipeB:
    <RecipeB>
    <RecipeJSONB>
    
    Fusion Explanation:
    <Fusion Explanation>

    RecipeFusion:
    <RecipeFusion>
    <RecipeJSONFusion>
    """

    def __init__(self):
        self.expected_keys = {
            "OrigRecipeA",
            "CuisineA",
            "OrigRecipeB",
            "CuisineB",
            "RecipeA_Title",
            "RecipeA_JSON",
            "RecipeA_JSON_parsed",
            "RecipeB_Title",
            "RecipeB_JSON",
            "RecipeB_JSON_parsed",
            "Fusion_Explanation",
            "RecipeFusion_Title",
            "RecipeFusion_JSON",
            "RecipeFusion_JSON_parsed",
        }

    def extract_values(self, output_string: str) -> dict:
        extracted_data = {}

        # 1. Extract the "Original Recipes" line
        # Targeted regex just for this specific single line
        orig_pattern = r"Original Recipes\s*:\s*(?P<OrigRecipeA>[^(]+)\((?P<CuisineA>[^)]+)\)\s*\+\s*(?P<OrigRecipeB>[^(]+)\((?P<CuisineB>[^)]+)\)"
        orig_match = re.search(orig_pattern, output_string, re.IGNORECASE)
        if orig_match:
            for key, value in orig_match.groupdict().items():
                extracted_data[key] = value.strip()

        # Helper function: safely extract content between headers
        def get_section(start_header: str, end_headers: list) -> str:
            ends = "|".join([f"^{h}" for h in end_headers])
            # Look for the start header, capture everything lazily until an end header or the end of the string
            pattern = rf"^{start_header}\s*(.*?)(?=(?:{ends})|\Z)"
            match = re.search(pattern, output_string, re.DOTALL | re.MULTILINE)
            return match.group(1).strip() if match else ""

        # 2. Extract the raw text blocks for each section
        # We pass a list of potential "next headers" so the regex knows when to stop capturing
        recipe_a_block = get_section(
            r"RecipeA:",
            [
                r"RecipeB:",
                r"Fusion Explanation:",
                r"Fusion Strategy:",
                r"RecipeFusion:",
            ],
        )
        recipe_b_block = get_section(
            r"RecipeB:", [r"Fusion Explanation:", r"Fusion Strategy:", r"RecipeFusion:"]
        )
        fusion_exp = get_section(
            r"Fusion Explanation:", [r"RecipeFusion:", r"RecipeA:", r"RecipeB:"]
        )
        recipe_fusion_block = get_section(
            r"RecipeFusion:", [r"RecipeA:", r"RecipeB:", r"Fusion Explanation:"]
        )

        if fusion_exp:
            extracted_data["Fusion_Explanation"] = fusion_exp

        # Helper function: split a recipe block into its Title and JSON components
        def parse_recipe_block(block: str, prefix: str):
            if not block:
                return
            # Safest bet: The JSON payload starts at the first '{' or '['
            json_match = re.search(r"[\{\[]", block)
            if json_match:
                split_idx = json_match.start()
                extracted_data[f"{prefix}_Title"] = block[:split_idx].strip()
                extracted_data[f"{prefix}_JSON"] = block[split_idx:].strip()
            else:
                # Fallback: Just split by the first newline if no brackets are found
                parts = block.split("\n", 1)
                extracted_data[f"{prefix}_Title"] = (
                    parts[0].strip() if len(parts) > 0 else ""
                )
                extracted_data[f"{prefix}_JSON"] = (
                    parts[1].strip() if len(parts) > 1 else ""
                )

        # 3. Parse out the titles and JSONs from the captured blocks
        parse_recipe_block(recipe_a_block, "RecipeA")
        parse_recipe_block(recipe_b_block, "RecipeB")
        parse_recipe_block(recipe_fusion_block, "RecipeFusion")

        return extracted_data

    def validate(self, output_string: str):
        expected_keys = self.expected_keys

        # Call your new robust extraction method
        extracted_data = self.extract_values(output_string)

        breakpoint()

        # If it found at least some keys, proceed with validation
        if extracted_data:
            jsons_parsed_successfully = 0

            for key in ["RecipeA_JSON", "RecipeB_JSON", "RecipeFusion_JSON"]:
                if key in extracted_data and extracted_data[key]:
                    try:
                        recipe_str_fixed = re.sub(
                            r'"amount":\s*(.*?),',
                            r'"amount": "\1",',
                            extracted_data[key],
                        )
                        extracted_data[key + "_parsed"] = json.loads(recipe_str_fixed)
                        jsons_parsed_successfully += 1
                    except json.JSONDecodeError as e:
                        breakpoint()
                        print(f"JSON Parsing Error for {key}: {str(e)}")

            missing_keys = expected_keys - extracted_data.keys()
            # breakpoint()
            return dict(
                extracted_data=extracted_data,
                missing_keys=list(missing_keys),
                jsons_parsed_successfully=jsons_parsed_successfully,
            )
        else:
            # breakpoint()
            return dict(
                extracted_data=None,
                missing_keys=list(expected_keys),
                jsons_parsed_successfully=0,
                extra_stuff=0,
            )


class RecipeSchemaValidator:
    """
    Eval Component 1: Structural and Schema Validation.
    Checks if the output is valid JSON and if all required keys exist.
    """

    def validate(self, recipe_json: dict | str):
        """
        Main public function to validate the recipe JSON string.
        Returns:
            dict: {
                "json_parsed": int, (0/1)
                "ingredients_present": int, (0/1)
                "steps_present": int, (0/1)
                "invalid_ingredients": int,
                "invalid_steps": int,
                "error_log": list of str
            }
        """
        result = dict(
            json_parsed=False,
            ingredients_present=False,
            steps_present=False,
            invalid_ingredients=0,
            invalid_steps=0,
            error_log=[],
        )

        try:
            if isinstance(recipe_json, str):
                data = json.loads(recipe_json)
            else:
                data = recipe_json
        except json.JSONDecodeError as e:
            result["error_log"].append(f"JSON Parsing Error: {str(e)}")
            return result

        result["json_parsed"] = True

        # 1. Validate Ingredients
        if "ingredients" in data and isinstance(data["ingredients"], list):
            result["ingredients_present"] = True
            for idx, ing in enumerate(data["ingredients"]):
                if not self._is_valid_ingredient(ing):
                    result["invalid_ingredients"] += 1
                    result["error_log"].append(f"Ingredient {ing} invalid")
        else:
            result["error_log"].append("Missing 'ingredients' list.")

        # 3. Validate Steps
        if "steps" in data and isinstance(data["steps"], list):
            result["steps_present"] = True
            for idx, step in enumerate(data["steps"]):
                if not self._is_valid_step(step):
                    result["invalid_steps"] += 1
                    result["error_log"].append(f"Step {step} invalid")
        else:
            result["error_log"].append("Missing 'steps' list.")

        return result

    def _is_valid_ingredient(self, item):
        required_keys = {"name", "amount", "unit"}
        return required_keys.issubset(item.keys())

    def _is_valid_step(self, item):
        required_keys = {"instruction", "action", "inputs", "result_name", "metadata"}
        return required_keys.issubset(item.keys())


class RecipeDAGValidator:
    """
    Eval Component 2: Graph Integrity.
    Checks if the recipe forms a valid Directed Acyclic Graph (DAG).
    """

    def validate(self, json_data: dict):
        """ """
        result = dict(is_dag=0, message="")
        is_dag, msg = self.is_valid_dag(json_data)

        result["is_dag"] = 1 if is_dag else 0
        result["message"] = msg
        return result

    def is_valid_dag(self, json_data: dict):
        """
        Builds a graph from the dictionary and checks for cycles.
        Returns:
            tuple: (is_dag (bool), message (str))
        """
        try:
            G = self._build_graph(json_data)

            if not nx.is_directed_acyclic_graph(G):
                try:
                    cycle = nx.find_cycle(G)
                    return False, f"Cycle detected: {cycle}"
                except:
                    return False, "Cycle detected (unknown path)"

            return True, "Valid DAG"
        except Exception as e:
            return False, f"Graph Construction Error: {str(e)}"

    def _build_graph(self, data):
        G = nx.DiGraph()

        # Add Ingredients as root nodes
        for ing in data.get("ingredients", []):
            if "name" in ing:
                G.add_node(ing["name"], type="ingredient")

        # Process Steps
        for step in data.get("steps", []):
            # Add the result of this step as a node
            result = step["result_name"]
            G.add_node(result, type="step_result")

            # Add edges from inputs -> result
            inputs = step.get("inputs", [])
            for inp in inputs:
                # Note: You might want to check here if 'inp' actually exists
                # as a node, but that's a separate "Connectivity" check.
                # For DAG check, we just add the edge.
                # Add a check for whether inp exists
                G.add_edge(inp, result)

        return G


# class RecipeUsageValidator:
#     """
#     Eval Component 3: Ingredient Utilization.
#     Checks if every listed ingredient is used as an input at least once.
#     """

#     def validate(self, json_data: dict):
#         result = {}
#         all_used, unused_ing = self.check_usage(json_data)

#         result["all_ingredients_used"] = all_used
#         result["unused_ingredients"] = unused_ing

#         return result

#     def check_usage(self, json_data: dict):
#         """
#         Returns:
#             tuple: (all_used (bool), unused_list (list))
#         """
#         # 1. Collect all declared ingredient IDs
#         declared_ingredients = set()
#         for ing in json_data.get("ingredients", []):
#             if "id" in ing:
#                 declared_ingredients.add(ing["id"])

#         # 2. Collect all used inputs in steps
#         used_inputs = set()
#         for step in json_data.get("steps", []):
#             if "inputs" in step:
#                 for inp in step["inputs"]:
#                     used_inputs.add(inp)

#         # 3. Calculate unused ingredients
#         # We only care if an INGREDIENT is unused.
#         # (Intermediate steps might be unused too, but this specific metric is for ingredients)
#         unused_ingredients = list(declared_ingredients - used_inputs)

#         return len(unused_ingredients) == 0, unused_ingredients


class Validator:
    def __init__(self, target_recipe_keys: list = None):
        # Default keys to look for if none are provided
        self.target_recipe_keys = target_recipe_keys or [
            "RecipeA_JSON_parsed",
            "RecipeB_JSON_parsed",
            "RecipeFusion_JSON_parsed",
        ]

        # Initialize sub-validators
        self.format_validator = RecipeOutputFormatValidator()
        self.schema_validator = RecipeSchemaValidator()
        self.dag_validator = RecipeDAGValidator()

    def validate(self, output_str: str) -> dict:
        # 1. Run Format Validation / Extraction
        fmt_val_results = self.format_validator.validate(output_str)
        extracted_data = fmt_val_results.get("extracted_data", {})

        recipe_validation_results = {}

        # 2. Loop only through the keys defined in self.target_recipe_keys
        for recipe_key in self.target_recipe_keys:
            # Check if the key actually exists in the extracted data
            # if not extracted_data:
            #     breakpoint()

            if recipe_key not in extracted_data:
                recipe_validation_results[recipe_key] = {
                    "error": "Key not found in extracted data"
                }
                continue

            recipe_json = extracted_data[recipe_key]

            # 3. Run specific checks
            recipe_validation_results[recipe_key] = {
                "schema_validation": self.schema_validator.validate(recipe_json),
                "dag_validation": self.dag_validator.validate(recipe_json),
            }

        # 4. Return the full results object
        return {
            "format_validation": fmt_val_results,
            "recipe_validation": recipe_validation_results,
        }


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = "llama_8b_base.json"
    OUTPUT_FILENAME = "llama_8b_base_evals_deterministic.json"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    with open(os.path.join(FOLDER_PATH, INPUT_FILENAME), "r", encoding="utf-8") as f:
        data = json.load(f)

    validator = Validator()
    results_list = []
    for entry in data:
        output_str = entry["model_generated_response"]
        # breakpoint()
        results = validator.validate(output_str)
        # print(json.dumps(results["recipe_validation"], indent=2))
        results_list.append({"request_data": entry, "validation_results": results})

        # print(json.dumps(results["recipe_validation"], indent=2))
        # print()
        # breakpoint()

    # Save the results to a new JSON file
    with open(os.path.join(FOLDER_PATH, OUTPUT_FILENAME), "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=4)

    # print(json.dumps(results, indent=4))
