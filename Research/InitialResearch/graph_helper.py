import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, VGAE
from torch_geometric.data import Data, HeteroData
from torch_geometric.utils import negative_sampling, add_self_loops
from sentence_transformers import SentenceTransformer

from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.transforms import RandomLinkSplit


# --- 1. DATA PROCESSING ---
class RecipeGraph:
    def __init__(self, recipes, attributes):
        self.recipes = recipes
        self.attributes = attributes

        self.name_to_id_map = {node_type: {} for node_type in ["recipe"] + attributes}
        self.id_to_name_map = {node_type: {} for node_type in ["recipe"] + attributes}

    def setMaps(self):
        recipe_ids = list(set([r["id"] for r in self.recipes]))
        self.name_to_id_map["recipe"].update(
            dict(zip(recipe_ids, range(len(recipe_ids))))
        )
        self.id_to_name_map["recipe"].update(
            dict(zip(range(len(recipe_ids)), recipe_ids))
        )

        for attr in self.attributes:
            all_attrs = set()
            for r in self.recipes:
                all_attrs.update(r[attr])

            all_attrs = list(all_attrs)
            self.name_to_id_map[attr].update(
                dict(zip(all_attrs, range(len(all_attrs))))
            )
            self.id_to_name_map[attr].update(
                dict(zip(range(len(all_attrs)), all_attrs))
            )

    def getNodes(self):
        nodes = {
            node_type: list(node_mapping.values())
            for node_type, node_mapping in self.name_to_id_map.items()
        }
        return nodes

    def getEdges(self):
        edge_types = [("recipe", "has", attr) for attr in self.attributes]
        rev_edge_types = [(attr, "rev_has", "recipe") for attr in self.attributes]
        edges = {edge_type: [] for edge_type in edge_types + rev_edge_types}

        for r in self.recipes:
            recipe_id = self.name_to_id_map["recipe"][r["id"]]
            for attr in self.attributes:
                for a in r[attr]:
                    attr_id = self.name_to_id_map[attr][a]
                    edges[("recipe", "has", attr)].append((recipe_id, attr_id))
                    edges[(attr, "rev_has", "recipe")].append((attr_id, recipe_id))

        return edges

    def getInitialFeatures(self, elements):
        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        elements_embeddings = model.encode(elements)
        return elements_embeddings

    def getHeteroData(self):
        self.setMaps()
        data = HeteroData()

        for node_type, ids in self.getNodes().items():
            # breakpoint()
            data[node_type].node_id = torch.tensor(ids)

        # for node_type in self.attributes:
        #     attributes_str = list(self.name_to_id_map[node_type].keys())
        #     attributes_embeddings = self.getInitialFeatures(attributes_str)
        #     data[node_type].x = torch.tensor(attributes_embeddings, dtype=torch.float)

        for edge_type, edges in self.getEdges().items():
            data[edge_type].edge_index = (
                torch.tensor(edges, dtype=torch.long).t().contiguous()
            )

        return data

    def getDataSplits(self, data):
        # 1. SETUP SPLIT
        # We want to predict these three relationships
        edge_types_to_predict = [
            ("recipe", "has", "ingredients"),
            ("recipe", "has", "cuisine"),
            ("recipe", "has", "flavor_profile"),
            ("recipe", "has", "texture"),
        ]

        transform = RandomLinkSplit(
            num_val=0.1,
            num_test=0.1,
            edge_types=edge_types_to_predict,
            rev_edge_types=[
                (et[2], f"rev_{et[1]}", et[0]) for et in edge_types_to_predict
            ],
            add_negative_train_samples=False,  # IMPORTANT: Disable here, let Loader do it
            neg_sampling_ratio=0.0,  # We prefer on-the-fly neg sampling in loader
            disjoint_train_ratio=0.3,  # 30% of training edges used for supervision
        )

        train_data, val_data, test_data = transform(data)
        return train_data, val_data, test_data

    def getDataLoader(self, data, batch_size=32):
        test_edge_type = ("recipe", "has", "ingredients")
        loader = LinkNeighborLoader(
            data,
            num_neighbors=[10, 5],  # Sample 10 neighbors (hop 1), 5 (hop 2)
            batch_size=batch_size,
            # We tell it to sample from ALL our target edge types
            edge_label_index=(
                test_edge_type,
                data.edge_label_index_dict[test_edge_type],
            ),
            edge_label=data.edge_label_dict[test_edge_type],
            neg_sampling_ratio=1,  # For every real edge, sample 1 fake edge
            shuffle=True,
        )

        return loader


if __name__ == "__main__":
    with open("recipes_attributes_processed.json") as f:
        recipes = json.load(f)

    attributes = ["ingredients", "cuisine", "texture", "flavor_profile"]
    recipe_graph = RecipeGraph(recipes, attributes)
    data = recipe_graph.getHeteroData()
    print(data)
    breakpoint()

    # # --- 2. MODEL DEFINITION ---
    # class GraphAutoEncoder(VGAE):
    #     def __init__(self, in_channels, hidden_channels):
    #         super(GraphAutoEncoder, self).__init__()
    #         self.conv1 = SAGEConv(in_channels, hidden_channels)
    #         self.conv2 = SAGEConv(hidden_channels, hidden_channels)

    #     def encode(self, x, edge_index):
    #         x = self.conv1(x, edge_index)
    #         return self.conv2(x, edge_index)

    #     def decode(self, z, edge_index):
    #         return (z[edge_index[0]] * z[edge_index[1]]).sum(dim=1)

    # # --- 3. TRAINING LOOP ---
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = GraphAutoEncoder(in_channels=recipe_graph.x.shape[1], hidden_channels=16).to(device)
    # optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # data = Data(x=recipe_graph.x.to(device), edge_index=recipe_graph.edge_index.to(device))

    # for epoch in range(100):
    #     model.train()
    #     optimizer.zero_grad()
    #     z = model.encode(data.x, data.edge_index)
    #     loss = model.recon_loss(z, data.edge_index)
    #     loss.backward()
    #     optimizer.step()

    #     print(f"Epoch: {epoch}, Loss: {loss.item()}")

    # # --- 4. INFERENCE ---
    # model.eval()
    # with torch.no_grad():
    #     z = model.encode(data.x, data.edge_index)
    #     neg_edge_index = negative_sampling(data.edge_index, num_nodes=data.num_nodes, num_neg_samples=100)
    #     pos_edge_index = data.edge_index
    #     pos_loss = model.recon_loss(z, pos_edge_index)
    #     neg_loss = model.recon_loss(z, neg_edge_index)
    #     print(f"Positive Loss: {pos_loss.item()}, Negative Loss: {neg_loss.item()}")
