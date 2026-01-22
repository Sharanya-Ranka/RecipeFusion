import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, VGAE
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling, add_self_loops
from sentence_transformers import SentenceTransformer
import json
from sentence_transformers import SentenceTransformer
from functools import reduce


# --- 1. DATA PROCESSING ---
class RecipeGraphPyG:
    def __init__(self, recipes, attributes):
        self.recipes = recipes
        self.attributes = attributes

    def setEdges(self):
        recipes = self.recipes
        all_attrs = set()
        all_attr_values = {attr_key: set() for attr_key in self.attributes}

        for r in recipes:
            for attr in self.attributes:
                all_attr_values[attr].update(r[attr])

        self.all_attr_values = all_attr_values
        self.all_attrs = list(
            set(reduce(lambda x, y: x.union(y), all_attr_values.values()))
        )
        all_attrs = self.all_attrs
        self.attr_to_idx = {attr: i + len(recipes) for i, attr in enumerate(all_attrs)}

        self.attr_to_idx.update(
            {recipe["title"]: i for i, recipe in enumerate(recipes)}
        )
        # breakpoint()

        # Create Edges (Recipe Index <-> Attribute Index)
        edge_list = []
        for i, r in enumerate(recipes):
            cur_attributes = []
            for attr in self.attributes:
                cur_attributes.extend(r[attr])

            for attr in cur_attributes:
                attr_idx = self.attr_to_idx[attr]
                edge_list.append([i, attr_idx])  # Recipe to Attr
                edge_list.append([attr_idx, i])  # Attr to Recipe (Undirected)

        self.edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        self.num_nodes = len(recipes) + len(all_attrs)

    def setInitialFeatures(self):
        model = SentenceTransformer("all-MiniLM-L6-v2")
        elements = list(self.attr_to_idx.keys())
        elements_embeddings = model.encode(elements)
        self.x = torch.tensor(elements_embeddings, dtype=torch.float)


# --- 2. MODEL BUILDING ---
class GNNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # Using SAGEConv (from the GraphSAGE paper you read!)
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv_mu = SAGEConv(hidden_channels, out_channels)
        self.conv_logvar = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv_mu(x, edge_index), self.conv_logvar(x, edge_index)


# --- 3. TRAINING & DENOISING ---
def train_vgae(model, data, epochs=100):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # DENOISING: Randomly sample a subset of edges to train on
        # model.encode calls our GNNEncoder
        z = model.encode(data.x, data.edge_index)

        # Loss includes Reconstruction (do these edges exist?) + KL Divergence
        loss = (
            model.recon_loss(z, data.edge_index)
            + (1 / data.num_nodes) * model.kl_loss()
        )

        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(f"Epoch {epoch:03d}, Loss: {loss.item():.4f}")


def get_scores(model, graph_data, user_features):
    model.eval()
    with torch.no_grad():
        # 1. Get embeddings for ALL nodes
        z = model.encode(graph_data.x, graph_data.edge_index)

        # 2. Create a "Pseudo-Recipe" embedding by averaging user-selected attributes
        # (This is a common shortcut for inference on new nodes)
        attr_indices = [
            graph_data.attr_to_idx[a]
            for a in user_features
            if a in graph_data.attr_to_idx
        ]
        if not attr_indices:
            return "No valid attributes found"

        new_recipe_z = z[attr_indices].mean(dim=0, keepdim=True)

        # 3. Link Prediction: Dot product between New Recipe and ALL Attribute nodes
        attr_start_idx = len(graph_data.recipes)
        attr_zs = z[attr_start_idx:]

        scores = torch.sigmoid(torch.matmul(new_recipe_z, attr_zs.t()))
        return scores


# --- 4. INFERENCE ---
def suggest_attributes(model, graph_data, user_features, top_k=5):
    model.eval()
    with torch.no_grad():
        # 1. Get embeddings for ALL nodes
        z = model.encode(graph_data.x, graph_data.edge_index)

        # 2. Create a "Pseudo-Recipe" embedding by averaging user-selected attributes
        # (This is a common shortcut for inference on new nodes)
        attr_indices = [
            graph_data.attr_to_idx[a]
            for a in user_features
            if a in graph_data.attr_to_idx
        ]
        if not attr_indices:
            return "No valid attributes found"

        new_recipe_z = z[attr_indices].mean(dim=0, keepdim=True)

        # 3. Link Prediction: Dot product between New Recipe and ALL Attribute nodes
        attr_start_idx = len(graph_data.recipes)
        attr_zs = z[attr_start_idx:]

        scores = torch.sigmoid(torch.matmul(new_recipe_z, attr_zs.t()))
        probs, indices = torch.sort(scores[0], descending=True)
        # breakpoint()

        # 4. Rank
        # probs, indices = torch.topk(scores[0], k=top_k)
        return [
            (graph_data.all_attrs[i], probs[j].item()) for j, i in enumerate(indices)
        ]


def compare_scores(model, graph_data, user_features1, user_features2):
    scores1 = get_scores(model, graph_data, user_features1)
    scores2 = get_scores(model, graph_data, user_features2)

    prob_diffs, indices = torch.sort(scores2[0] - scores1[0], descending=True)
    attributes = [
        (graph_data.all_attrs[i], prob_diffs[j].item()) for j, i in enumerate(indices)
    ]

    for attr, score in attributes:
        if attr in graph_helper.all_attr_values["ingredients"]:
            print(f"-> {attr} ({score:.2%})")

    return None


# # --- EXECUTION ---
# raw_data = [
#     {"ingredients": ["pasta", "tomato"], "cuisine": ["Italian"], "flavour": ["savory"]},
#     {"ingredients": ["curry", "rice"], "cuisine": ["Indian"], "flavour": ["spicy"]},
#     {
#         "ingredients": ["tortilla", "beans"],
#         "cuisine": ["Mexican"],
#         "flavour": ["spicy"],
#     },
# ]
filename = "recipes_attributes_processed.json"
with open(filename, "r") as fp:
    raw_data = json.load(fp)

unique_recipes = []
recipes_seen = set()
for recipe in raw_data:
    title = recipe["title"]
    if title not in recipes_seen:
        unique_recipes.append(recipe)
        recipes_seen.add(title)


# breakpoint()
graph_helper = RecipeGraphPyG(
    unique_recipes, ["cuisine", "flavor_profile", "texture", "ingredients"]
)
graph_helper.setEdges()
graph_helper.setInitialFeatures()

# breakpoint()
# Wrap in PyG Data object
data = Data(x=graph_helper.x, edge_index=graph_helper.edge_index)

# Initialize VGAE with our SAGEEncoder
# in_channels is the size of our identity matrix (num_nodes)
model = VGAE(GNNEncoder(data.x.shape[1], 32, 16))

train_vgae(model, data, epochs=300)


def print_ingredient_suggestions(user_tags, top_k=5):
    global model, graph_helper

    print(f"\nIf the recipe is {user_tags}, suggested additions:")
    attributes = suggest_attributes(model, graph_helper, user_tags, top_k=20)
    for attr, score in attributes:
        if (
            attr not in user_tags
            and attr in graph_helper.all_attr_values["ingredients"]
        ):
            print(f"-> {attr} ({score:.2%})")


# Test Inference
# user_tags = ["Indian"]
# print_ingredient_suggestions(user_tags)

# user_tags = ["American", "savoury"]
# print_ingredient_suggestions(user_tags)

compare_scores(model, graph_helper, ["American", "savoury"], ["Mediterranean"])

# user_tags = ["Indian", "American"]
# print_ingredient_suggestions(user_tags)

# user_tags = ["indian", "american", "legumes"]
# print_ingredient_suggestions(user_tags)

# user_tags = ["indian", "american", "beef"]
# print_ingredient_suggestions(user_tags)

# breakpoint()
