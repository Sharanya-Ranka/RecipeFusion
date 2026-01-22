import ast

code = "x = 1 + 2"
tree = ast.parse(code)

# ast.dump() lets you see the structure
print(ast.dump(tree, indent=4))
