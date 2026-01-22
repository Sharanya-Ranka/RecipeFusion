import json
import networkx as nx


class RecipeSchemaValidator:
    """
    Eval Component 1: Structural and Schema Validation.
    Checks if the output is valid JSON and if all required keys exist.
    """

    def validate(self, json_string: str):
        """
        Main public function to validate the recipe JSON string.
        Returns:
            tuple: (total_failures, total_items, error_log)
        """
        failures = 0
        total_items = 0
        error_log = []

        try:
            data = json.loads(json_string)
        except json.JSONDecodeError as e:
            return 1, 0, [f"JSON Parsing Error: {str(e)}"]

        # 1. Validate Ingredients
        if "ingredients" in data and isinstance(data["ingredients"], list):
            for idx, ing in enumerate(data["ingredients"]):
                total_items += 1
                if not self._is_valid_ingredient(ing):
                    failures += 1
                    error_log.append(f"Ingredient at index {idx} missing keys.")
        else:
            error_log.append("Missing 'ingredients' list.")
            failures += 1  # Counting the missing list as a failure

        # 2. Validate Containers
        if "containers" in data and isinstance(data["containers"], list):
            for idx, cont in enumerate(data["containers"]):
                total_items += 1
                if not self._is_valid_container(cont):
                    failures += 1
                    error_log.append(f"Container at index {idx} missing keys.")
        else:
            # If containers are optional in your schema, remove this else block
            error_log.append("Missing 'containers' list.")
            failures += 1

        # 3. Validate Steps
        if "steps" in data and isinstance(data["steps"], list):
            for idx, step in enumerate(data["steps"]):
                total_items += 1
                if not self._is_valid_step(step):
                    failures += 1
                    error_log.append(f"Step at index {idx} invalid structure.")
        else:
            error_log.append("Missing 'steps' list.")
            failures += 1

        return failures, total_items, error_log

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


# --- DEMONSTRATION ---

if __name__ == "__main__":
    # Example JSON string (simulating LLM output)
    valid_recipe_str = """
    {
      "ingredients": [
        {"id": "flour", "name": "Flour", "amount": 1, "unit": "cup"},
        {"id": "water", "name": "Water", "amount": 0.5, "unit": "cup"}
      ],
      "containers": [
        {"id": "bowl", "name": "Mixing Bowl"}
      ],
      "steps": [
        {"comment": "Start Mixing"},
        {
          "action": "MIX",
          "inputs": ["flour", "water"],
          "result_name": "dough",
          "instruction": "Mix well."
        },
        {
          "action": "REST",
          "inputs": ["dough"],
          "result_name": "final_dish"
        }
      ]
    }
    """

    # 1. Run Schema Validation
    schema_validator = RecipeSchemaValidator()
    failures, total, logs = schema_validator.validate(valid_recipe_str)
    print(f"Schema Check: Failures: {failures}/{total}")
    if logs:
        print(f"Logs: {logs}")

    # Parse JSON for the next two validators (since they expect dicts, not strings)
    recipe_data = json.loads(valid_recipe_str)

    # 2. Run DAG Validation
    dag_validator = RecipeDAGValidator()
    is_dag, msg = dag_validator.is_valid_dag(recipe_data)
    print(f"DAG Check: {msg}")

    # 3. Run Usage Validation
    usage_validator = RecipeUsageValidator()
    all_used, unused = usage_validator.check_usage(recipe_data)
    print(f"Usage Check: All ingredients used? {all_used}")
    if unused:
        print(f"Unused: {unused}")
