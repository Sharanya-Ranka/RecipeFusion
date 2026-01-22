import ast

source_code = """
# --- 1. DEFINE INGREDIENTS ---

# Explicit Inputs

Milk = Ingredient(amount=12, unit="cup", name="1% Milk")

Blueberries = Ingredient(amount=12, unit="cup", name="Raw Blueberries")

Water = Ingredient(amount=12, unit="cup", name="Bottled Water")

GingerAle = Ingredient(amount=1, unit="cup", name="Ginger Ale")



# Implicit Inputs (Found in instructions)

IceCubes = Ingredient(amount="to taste", unit="", name="Ice Cubes")





# --- 2. PREPARATION PHASE ---

# Step 1: Prepare the Blender Mixture

BlenderBase = Mix(Milk, Blueberries, IceCubes)





# --- 3. COOKING PHASE ---

# Step 2: Blend the mixture

SmoothieBase = Blend(BlenderBase, time="30 seconds")





# --- 4. FINISHING ---

# Step 3: Pour into glasses

PouredDrink = Place(SmoothieBase, container="tall glasses")



# Step 4: Top with ginger ale and stir

FinalDrink = Mix(PouredDrink, GingerAle)
"""


class RecipeParser(ast.NodeVisitor):
    def __init__(self):
        self.ingredients = {}
        self.containers = {}
        self.steps = []

    def visit_Assign(self, node):
        """
        Catches all lines like:
        VarName = Function(...)
        """
        # Get the variable name (Left hand side)
        target_var = node.targets[0].id

        # Get the function call (Right hand side)
        if isinstance(node.value, ast.Call):
            call_node = node.value
            func_name = call_node.func.id

            # 1. Handle Ingredients
            if func_name == "Ingredient":
                self._parse_ingredient(target_var, call_node)

            # 2. Handle Containers
            elif func_name == "Container":
                self._parse_container(target_var, call_node)

            # 3. Handle Actions (Mix, Blend, etc.)
            else:
                self._parse_action(target_var, func_name, call_node)

    def _parse_ingredient(self, var_name, call_node):
        data = self._extract_kwargs(call_node)
        self.ingredients[var_name] = data

    def _parse_container(self, var_name, call_node):
        data = self._extract_kwargs(call_node)
        self.containers[var_name] = data

    def _parse_action(self, var_name, func_name, call_node):
        # Extract positional args (the inputs)
        inputs = []
        for arg in call_node.args:
            if isinstance(arg, ast.Name):
                inputs.append(arg.id)
            elif isinstance(arg, ast.Constant):  # For simple strings/numbers
                inputs.append(arg.value)

        # Extract keyword args (parameters)
        params = self._extract_kwargs(call_node)

        self.steps.append(
            {
                "output": var_name,
                "action": func_name,
                "inputs": inputs,
                "params": params,
            }
        )

    def _extract_kwargs(self, call_node):
        """Helper to turn keyword arguments into a python dict"""
        kwargs = {}
        for keyword in call_node.keywords:
            # keyword.arg is the name (e.g., 'amount')
            # keyword.value is the node (we need to unwrap it)
            if isinstance(keyword.value, ast.Constant):
                kwargs[keyword.arg] = keyword.value.value
            elif isinstance(keyword.value, ast.Name):
                kwargs[keyword.arg] = keyword.value.id
        return kwargs


# --- USAGE ---
tree = ast.parse(source_code)
parser = RecipeParser()
print(ast.dump(tree, indent=4))
# parser.visit(tree)

# print("--- INGREDIENTS ---")
# print(parser.ingredients)

# print("\n--- STEPS ---")
# for step in parser.steps:
#     print(step)
