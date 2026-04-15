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

    Fusion Strategy:
    <Fusion Strategy>

    Fusion Explanation:
    <Fusion Explanation>

    RecipeFusion:
    <RecipeFusion>
    <RecipeJSONFusion>
    """

    def __init__(self):
        self.pattern = self.get_pattern()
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
            "Fusion_Strategy",
            "Fusion_Explanation",
            "RecipeFusion_Title",
            "RecipeFusion_JSON",
            "RecipeFusion_JSON_parsed",
        }

    def validate(self, output_string: str):
        pattern = self.pattern
        expected_keys = self.expected_keys

        # Search the text
        match = pattern.search(output_string)

        # breakpoint()
        if match:
            # Extract the groups and strip any lingering whitespace/newlines
            extracted_data = {
                key: value.strip() for key, value in match.groupdict().items()
            }

            jsons_parsed_successfully = 0

            for key in ["RecipeA_JSON", "RecipeB_JSON", "RecipeFusion_JSON"]:
                try:
                    extracted_data[key + "_parsed"] = json.loads(extracted_data[key])
                    jsons_parsed_successfully += 1
                except json.JSONDecodeError as e:
                    # breakpoint()
                    print(f"JSON Parsing Error for {key}: {str(e)}")

            missing_keys = expected_keys - extracted_data.keys()

            return dict(
                extracted_data=extracted_data,
                missing_keys=list(missing_keys),
                jsons_parsed_successfully=jsons_parsed_successfully,
                extra_stuff=len(
                    [k for k in extracted_data.keys() if k.startswith("extra_stuff")]
                ),
            )
        else:
            breakpoint()
            return dict(
                extracted_data=None,
                missing_keys=list(expected_keys),
                jsons_parsed_successfully=0,
                extra_stuff=0,
            )

    def get_pattern(self):
        pattern = re.compile(
            r"""
            ^\s*Original\sRecipes\s*:\s*(?P<OrigRecipeA>.+?)\s*\((?P<CuisineA>[^\)]+)\)\s*\+\s*(?P<OrigRecipeB>.+?)\s*\((?P<CuisineB>[^\)]+)\)\s*
            ^RecipeA:\s*
            (?P<RecipeA_Title>[^\n]+)\s+
            (?P<RecipeA_JSON>.*?)\s*
            ^RecipeB:\s*
            (?P<RecipeB_Title>[^\n]+)\s+
            (?P<RecipeB_JSON>[^\n]+)\s*
            (?P<extra_stuff0>.*?)
            ^Fusion\sStrategy:\s*
            (?P<Fusion_Strategy>.*?)\s*
            ^Fusion\sExplanation:\s*
            (?P<Fusion_Explanation>.*?)\s*
            ^RecipeFusion:\s*
            (?P<RecipeFusion_Title>[^\n]+)\s+
            (?P<RecipeFusion_JSON>[^\n]+)\s*
            (?P<extra_stuff1>.*)
        """,
            re.DOTALL | re.MULTILINE | re.VERBOSE,
        )
        return pattern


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
                "containers_present": int, (0/1)
                "steps_present": int, (0/1)
                "invalid_ingredients": int,
                "invalid_containers": int,
                "invalid_steps": int,
                "error_log": list of str
            }
        """
        result = dict(
            json_parsed=False,
            ingredients_present=False,
            containers_present=False,
            steps_present=False,
            invalid_ingredients=0,
            invalid_containers=0,
            invalid_steps=0,
            error_log=[],
        )
        failures = 0
        total_items = 0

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
                total_items += 1
                if not self._is_valid_ingredient(ing):
                    failures += 1
                    result["invalid_ingredients"] += 1
                    result["error_log"].append(f"Ingredient {ing} invalid")
        else:
            result["error_log"].append("Missing 'ingredients' list.")
            failures += 1  # Counting the missing list as a failure

        # 2. Validate Containers
        if "containers" in data and isinstance(data["containers"], list):
            result["containers_present"] = True
            for idx, cont in enumerate(data["containers"]):
                total_items += 1
                if not self._is_valid_container(cont):
                    failures += 1
                    result["invalid_containers"] += 1
                    result["error_log"].append(f"Container {cont} invalid")
        else:
            # If containers are optional in your schema, remove this else block
            result["error_log"].append("Missing 'containers' list.")
            failures += 1

        # 3. Validate Steps
        if "steps" in data and isinstance(data["steps"], list):
            result["steps_present"] = True
            for idx, step in enumerate(data["steps"]):
                total_items += 1
                if not self._is_valid_step(step):
                    failures += 1
                    result["invalid_steps"] += 1
                    result["error_log"].append(f"Step {step} invalid")
        else:
            result["error_log"].append("Missing 'steps' list.")
            failures += 1

        return result

    def _is_valid_ingredient(self, item):
        required_keys = {"id", "name", "amount", "unit"}
        return required_keys.issubset(item.keys())

    def _is_valid_container(self, item):
        required_keys = {"id", "name"}
        return required_keys.issubset(item.keys())

    def _is_valid_step(self, item):
        # Case A: It is a Comment
        if "comment" in item:
            # Should have ONLY "comment"
            return len(item) == 1

        # Case B: It is an Action Step
        required_keys = {"action", "inputs", "result_name"}
        # Note: 'instruction' or 'visual_cue' might be optional extra keys,
        # but the prompt specifically asked to check for these 3.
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
            if "id" in ing:
                G.add_node(ing["id"], type="ingredient")

        # Process Steps
        for step in data.get("steps", []):
            # Skip comments
            if "comment" in step:
                continue

            # Add the result of this step as a node
            if "result_name" in step:
                result = step["result_name"]
                G.add_node(result, type="step_result")

                # Add edges from inputs -> result
                inputs = step.get("inputs", [])
                for inp in inputs:
                    # Note: You might want to check here if 'inp' actually exists
                    # as a node, but that's a separate "Connectivity" check.
                    # For DAG check, we just add the edge.
                    G.add_edge(inp, result)

        return G


class RecipeUsageValidator:
    """
    Eval Component 3: Ingredient Utilization.
    Checks if every listed ingredient is used as an input at least once.
    """

    def validate(self, json_data: dict):
        result = {}
        all_used, unused_ing = self.check_usage(json_data)

        result["all_ingredients_used"] = all_used
        result["unused_ingredients"] = unused_ing

        return result

    def check_usage(self, json_data: dict):
        """
        Returns:
            tuple: (all_used (bool), unused_list (list))
        """
        # 1. Collect all declared ingredient IDs
        declared_ingredients = set()
        for ing in json_data.get("ingredients", []):
            if "id" in ing:
                declared_ingredients.add(ing["id"])

        # 2. Collect all used inputs in steps
        used_inputs = set()
        for step in json_data.get("steps", []):
            if "inputs" in step:
                for inp in step["inputs"]:
                    used_inputs.add(inp)

        # 3. Calculate unused ingredients
        # We only care if an INGREDIENT is unused.
        # (Intermediate steps might be unused too, but this specific metric is for ingredients)
        unused_ingredients = list(declared_ingredients - used_inputs)

        return len(unused_ingredients) == 0, unused_ingredients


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
        self.usage_validator = RecipeUsageValidator()

    def validate(self, output_str: str) -> dict:
        # 1. Run Format Validation / Extraction
        fmt_val_results = self.format_validator.validate(output_str)
        extracted_data = fmt_val_results.get("extracted_data", {})

        recipe_validation_results = {}

        # 2. Loop only through the keys defined in self.target_recipe_keys
        for recipe_key in self.target_recipe_keys:
            # Check if the key actually exists in the extracted data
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
                "usage_validation": self.usage_validator.validate(recipe_json),
            }

        # 4. Return the full results object
        return {
            "format_validation": fmt_val_results,
            "recipe_validation": recipe_validation_results,
        }


if __name__ == "__main__":
    # Hardcoded paths
    FOLDER_PATH = r"D:\Sharanya Personal\RecipeResearch\Results"
    INPUT_FILENAME = "retrieved_results.json"
    OUTPUT_FILENAME = "evals_deterministic.json"

    # Ensure folder exists
    if not os.path.exists(FOLDER_PATH):
        os.makedirs(FOLDER_PATH)

    with open(os.path.join(FOLDER_PATH, INPUT_FILENAME), "r", encoding="utf-8") as f:
        data = json.load(f)

    validator = Validator()
    results_list = []
    for entry in data:
        output_str = entry["llm_output"]["choices"][0]["message"]["content"]
        results = validator.validate(output_str)
        results_list.append({"request_data": entry, "validation_results": results})

        # print(json.dumps(results["recipe_validation"], indent=2))
        # print()
        # breakpoint()

    # Save the results to a new JSON file
    with open(os.path.join(FOLDER_PATH, OUTPUT_FILENAME), "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=4)

    # print(json.dumps(results, indent=4))
