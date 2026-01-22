import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.data import HeteroData


# --- 1. BASE MODULES ---


class GNN(torch.nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        # Standard homogeneous GNN definition
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        # self.conv3 = SAGEConv(hidden_channels, hidden_channels)
        # self.conv4 = SAGEConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        # x = F.relu(self.conv2(x, edge_index))
        x = self.conv2(x, edge_index)
        # x = F.relu(self.conv3(x, edge_index))
        # x = self.conv4(x, edge_index)
        return x


class Classifier(torch.nn.Module):
    def forward(self, x_src, x_dst, edge_label_index):
        # Convert node embeddings to edge-level representations
        edge_feat_src = x_src[edge_label_index[0]]
        edge_feat_dst = x_dst[edge_label_index[1]]

        # Dot product to check similarity/existence of edge
        return (edge_feat_src * edge_feat_dst).sum(dim=-1)


# --- 2. MAIN MODEL ---


class RecipeRecModel(torch.nn.Module):
    def __init__(self, data: HeteroData, hidden_channels: int, node_config: dict):
        super().__init__()
        self.node_config = node_config

        # A. Input Encoders (Per Node Type)
        # We store them in a ModuleDict so we can iterate over them by name
        self.input_encoders = nn.ModuleDict()

        for node_type, input_dim in node_config.items():
            if input_dim is None:
                # No features (e.g. Recipe, Texture) -> Learnable Embedding
                num_nodes = data[node_type].num_nodes
                self.input_encoders[node_type] = nn.Embedding(
                    num_nodes, hidden_channels
                )
            else:
                # Has features (e.g. Ingredients) -> Linear Transformation
                self.input_encoders[node_type] = nn.Linear(input_dim, hidden_channels)

        # breakpoint()

        # B. Core GNN (Converted to Hetero)
        self.gnn = GNN(hidden_channels)
        self.gnn = to_hetero(self.gnn, metadata=data.metadata(), aggr="sum")

        # breakpoint()

        # C. Decoder Projections (Per Node Type)
        # "Applies a node-type based linear transformation on each embedding"
        self.decoder_projections = nn.ModuleDict()
        for node_type in node_config.keys():
            self.decoder_projections[node_type] = nn.Linear(
                hidden_channels, hidden_channels
            )

        # breakpoint()

        # D. Final Classifier
        self.classifier = Classifier()

    def forward(
        self, data: HeteroData, target_edge_type: tuple, edge_label_index: torch.Tensor
    ):
        """
        Args:
            data: The entire HeteroData object
            target_edge_type: Tuple like ('recipe', 'has', 'ingredients') indicating which relation we are predicting
            edge_label_index: The indices of edges to predict (2, num_edges)
        """

        # 1. Encode Inputs (Transform raw features/IDs to Hidden Dim)
        x_dict = {}
        for node_type, encoder in self.input_encoders.items():
            if isinstance(encoder, nn.Embedding):
                # Use node_id for embeddings
                x_dict[node_type] = encoder(data[node_type].node_id)
            else:
                # Use x for Linear layers
                x_dict[node_type] = encoder(data[node_type].x)

        # breakpoint()

        # 2. Apply Heterogeneous GNN
        # x_dict now contains refined embeddings for all node types
        x_dict = self.gnn(x_dict, data.edge_index_dict)

        # breakpoint()

        # 3. Apply Decoder Linear Transformations
        for node_type, projector in self.decoder_projections.items():
            x_dict[node_type] = projector(x_dict[node_type])

        # breakpoint()

        # 4. Calculate Link Probabilities
        # Extract the source and destination types from the edge type tuple
        src_type, _, dst_type = target_edge_type

        pred = self.classifier(x_dict[src_type], x_dict[dst_type], edge_label_index)

        return pred


# --- 3. INSTANTIATION EXAMPLE ---

# Assuming 'data' is your HeteroData object from the printout
# model = RecipeRecModel(data, hidden_channels=64, node_config=NODE_CONFIG)

# Example Forward Pass for one edge type (e.g., Recipe <-> Ingredients):
# edge_label_index would typically come from your RandomLinkSplit loader
# prediction = model(
#     data,
#     target_edge_type=("recipe", "has", "ingredients"),
#     edge_label_index=data["recipe", "has", "ingredients"].edge_label_index
# )
