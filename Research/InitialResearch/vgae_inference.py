import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, VGAE
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling, add_self_loops
from sentence_transformers import SentenceTransformer
import json
from sentence_transformers import SentenceTransformer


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

        # 4. Rank
        probs, indices = torch.topk(scores[0], k=top_k)
        return [
            (graph_data.all_attrs[i], probs[j].item()) for j, i in enumerate(indices)
        ]
