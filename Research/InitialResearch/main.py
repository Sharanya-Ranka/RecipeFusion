import graph_helper
import vgae_build_and_train as gnn_model
import gnn_trainer
import json


# --- CONFIGURATION ---
# specific input dimensions based on your HeteroData printout
# 'None' implies the node has no features 'x' and needs a learnable Embedding.
NODE_CONFIG = {
    "recipe": None,  # Recipe nodes are IDs only
    "ingredients": None,  # 384,  # Has x=[325, 384]
    "cuisine": None,  # 384,  # Has x=[133, 384]
    "texture": None,  # No features, needs Embedding
    "flavor_profile": None,  # 384,  # Has x=[43, 384]
}


if __name__ == "__main__":
    with open("recipes_attributes_processed.json") as f:
        recipes = json.load(f)
        recipes = recipes[:2000]  # For testing, use only first 100 recipes

    attributes = ["ingredients", "cuisine", "texture", "flavor_profile"]
    recipe_graph = graph_helper.RecipeGraph(recipes, attributes)
    data = recipe_graph.getHeteroData()

    model = gnn_model.RecipeRecModel(data, hidden_channels=64, node_config=NODE_CONFIG)

    train_data, val_data, test_data = recipe_graph.getDataSplits(data)
    # breakpoint()
    train_loader = recipe_graph.getDataLoader(train_data, batch_size=32)

    trainer = gnn_trainer.GNNTrainer(model, train_loader)
    trainer.train(epochs=70)
