import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import json
from collections import Counter
import pprint
import numpy as np
import random


class RecipeDataset(Dataset):
    def __init__(self, data, max_len=12):
        """
        data: List of dictionaries (as per DATA FORMAT)
        max_len: Max number of tags per characteristic to handle (for padding)
        """
        self.data = data
        self.max_len = max_len

        # self.get_stats()

        # 1. Build Vocabularies
        self.ingred_vocab = self._build_vocab("ingredients")
        self.cuisine_vocab = self._build_vocab("cuisine")
        self.flavor_vocab = self._build_vocab("flavor_profile")
        self.texture_vocab = self._build_vocab("texture")

        self.num_ingredients = len(self.ingred_vocab)

        # Inverse mapping for inference (Index -> String)
        self.idx_to_ingr = {v: k for k, v in self.ingred_vocab.items()}

    def get_stats(self):
        """Prints out average number of ingrendients and characteristics per recipe"""
        ingr_counts = []
        cuisine_counts = []
        flavor_counts = []
        texture_counts = []

        for entry in self.data:
            ingr_counts.append(len(entry.get("ingredients", [])))
            cuisine_counts.append(len(entry.get("cuisine", [])))
            flavor_counts.append(len(entry.get("flavor_profile", [])))
            texture_counts.append(len(entry.get("texture", [])))

        print(f"Avg Ingredients per Recipe: {sum(ingr_counts)/len(ingr_counts):.2f}")
        print(
            f"Avg Cuisine Tags per Recipe: {sum(cuisine_counts)/len(cuisine_counts):.2f}"
        )
        print(
            f"Avg Flavor Tags per Recipe: {sum(flavor_counts)/len(flavor_counts):.2f}"
        )
        print(
            f"Avg Texture Tags per Recipe: {sum(texture_counts)/len(texture_counts):.2f}"
        )

    def _build_vocab(self, key):
        """Creates a mapping of { 'item': index }"""
        unique_items = set()
        for entry in self.data:
            items = entry.get(key, [])
            # Handle potential None or missing keys
            if items:
                for item in items:
                    unique_items.add(item)

        # Start indices at 1, 0 is reserved for Padding in embedding layers
        return {item: i + 1 for i, item in enumerate(sorted(unique_items))}

    def _get_indices(self, raw_list, vocab):
        """Converts list of strings to list of indices with padding"""
        if not raw_list:
            return [0] * self.max_len

        indices = [vocab.get(item, 0) for item in raw_list]
        # Truncate or Pad
        if len(indices) > self.max_len:
            indices = indices[: self.max_len]
        else:
            indices += [0] * (self.max_len - len(indices))
        return indices

    def get_ingredient_class_weight(self):
        """Calculates class weights for ingredients based on frequency"""
        counts = np.zeros(self.num_ingredients)

        for entry in self.data:
            for item in entry.get("ingredients", []):
                if item in self.ingred_vocab:
                    idx = self.ingred_vocab[item] - 1
                    counts[idx] += 1.0

        pos_weights = (len(self.data) * np.ones(self.num_ingredients) - counts) / (
            counts + 1e-5
        )

        pos_weights = np.clip(pos_weights, a_min=None, a_max=100.0)

        # breakpoint()
        weight_tns = torch.tensor(pos_weights, dtype=torch.float)

        return weight_tns

    def _get_multihot_ingredients(self, raw_ingredients):
        """Converts ingredient list to k-dim binary vector"""
        vector = torch.zeros(self.num_ingredients)
        if not raw_ingredients:
            return vector

        for item in raw_ingredients:
            if item in self.ingred_vocab:
                # Indices in vocab start at 1, but tensor indices start at 0
                # We map vocab_id 1 -> tensor_idx 0
                idx = self.ingred_vocab[item] - 1
                vector[idx] = 1.0
        return vector

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Inputs (Characteristics)
        cuisine_idx = torch.tensor(
            self._get_indices(item.get("cuisine"), self.cuisine_vocab), dtype=torch.long
        )
        flavor_idx = torch.tensor(
            self._get_indices(item.get("flavor_profile"), self.flavor_vocab),
            dtype=torch.long,
        )
        texture_idx = torch.tensor(
            self._get_indices(item.get("texture"), self.texture_vocab), dtype=torch.long
        )

        all_ingredients = item.get("ingredients", [])
        ingr_present_ratio = np.random.rand()
        ingr_present = random.sample(
            all_ingredients, k=int(len(all_ingredients) * ingr_present_ratio)
        )
        ingr_absent = set(all_ingredients) - set(ingr_present)

        ingr_idx = torch.tensor(
            self._get_indices(all_ingredients, self.ingred_vocab), dtype=torch.long
        )

        # Target (Ingredients vector)
        ingr_target = self._get_multihot_ingredients(ingr_absent)

        # breakpoint()

        return cuisine_idx, flavor_idx, texture_idx, ingr_idx, ingr_target

    def decode_output(self, output_vector, k=20):
        """
        Returns the top k ingredients with their confidence scores.
        output_vector: Tensor of size (num_ingredients)
        k: Number of suggestions to return
        """
        # 1. Ensure we have probabilities (0 to 1).
        # If your model outputs raw logits (no sigmoid at the end), uncomment the line below:
        output_vector = torch.sigmoid(output_vector)

        # 2. Get the top K scores and indices
        scores, indices = torch.topk(output_vector, k)

        suggestions = []
        for score, idx in zip(scores, indices):
            # Map index back to string
            # Note: +1 offset usually needed if index 0 was reserved for padding
            name = self.idx_to_ingr.get(idx.item() + 1, "Unknown")

            # Append tuple (Name, Probability)
            suggestions.append((name, score.item()))

        return suggestions

    # def decode_output(self, output_vector, threshold=0.5):
    #     """Converts model output (probs) back to ingredient list"""
    #     indices = (output_vector > threshold).nonzero(as_tuple=True)[0]
    #     ingredients = [self.idx_to_ingr[idx.item() + 1] for idx in indices]
    #     return ingredients


class RecipeCVAE(nn.Module):
    def __init__(self, dataset, embed_dim=16, latent_dim=32, hidden_dim=128):
        super(RecipeCVAE, self).__init__()

        self.num_ingredients = dataset.num_ingredients
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # --- Embedding Layers (Bag Mode) ---
        # EmbeddingBag takes a list of indices (e.g., [Indian, Chinese]) and averages their vectors.
        # This creates a single representation for the "Fusion" concept.
        self.cuisine_emb = nn.EmbeddingBag(
            len(dataset.cuisine_vocab) + 1, embed_dim, padding_idx=0
        )
        self.flavor_emb = nn.EmbeddingBag(
            len(dataset.flavor_vocab) + 1, embed_dim, padding_idx=0
        )
        self.texture_emb = nn.EmbeddingBag(
            len(dataset.texture_vocab) + 1, embed_dim, padding_idx=0
        )
        self.ingred_emb = nn.EmbeddingBag(
            len(dataset.ingred_vocab) + 1, embed_dim, padding_idx=0
        )

        # Total size of the conditional vector
        self.cond_dim = embed_dim * 4

        # --- Encoder ---
        # Input: Ingredients (k-dim) + Conditions (cond_dim)
        # self.enc_fc1 = nn.Linear(self.num_ingredients + self.cond_dim, hidden_dim)
        self.enc_fc1 = nn.Linear(self.cond_dim, hidden_dim)
        self.enc_fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.enc_fc2_mu = nn.Linear(hidden_dim, latent_dim)
        self.enc_fc2_logvar = nn.Linear(hidden_dim, latent_dim)

        # --- Decoder ---
        # Input: Latent (z) + Conditions (cond_dim)
        self.dec_fc1 = nn.Linear(latent_dim + self.cond_dim, hidden_dim)
        self.dec_fc2 = nn.Linear(hidden_dim, self.num_ingredients)

        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()

    def encode(self, x, cond_vector):
        """
        x: Ingredient vector
        cond_vector: Concatenated embeddings of qualities
        """
        # inputs = torch.cat([x, cond_vector], dim=1)
        inputs = cond_vector
        h = self.relu(self.enc_fc1(inputs))
        h = self.dropout(h)
        h = self.relu(self.enc_fc3(h))
        h = self.dropout(h)
        return self.enc_fc2_mu(h), self.enc_fc2_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond_vector):
        inputs = torch.cat([z, cond_vector], dim=1)
        h = self.relu(self.dec_fc1(inputs))
        h = self.dropout(h)
        # op = torch.sigmoid(self.dec_fc2(h))
        op = self.dec_fc2(h)
        # breakpoint()
        return op

    def get_condition_vector(self, c_idx, f_idx, t_idx, i_idx):
        # EmbeddingBag averages the vectors for multiple tags
        c_emb = self.cuisine_emb(c_idx)
        f_emb = self.flavor_emb(f_idx)
        t_emb = self.texture_emb(t_idx)
        i_emb = self.ingred_emb(i_idx)
        return torch.cat([c_emb, f_emb, t_emb, i_emb], dim=1)

    def forward(self, c_idx, f_idx, t_idx, i_idx, x):
        cond_vector = self.get_condition_vector(c_idx, f_idx, t_idx, i_idx)

        # Encode
        mu, logvar = self.encode(x, cond_vector)
        z = self.reparameterize(mu, logvar)

        # Decode
        recon_x = self.decode(z, cond_vector)
        return recon_x, mu, logvar

    def inference(self, qualities_dict, dataset):
        """
        Generates ingredients based on qualities.
        qualities_dict: {'cuisine': ['Indian', 'Chinese'], 'flavor_profile': ['sweet'], ...}
        """
        self.eval()
        with torch.no_grad():
            # 1. Process Inputs using Dataset helper
            c_idx = torch.tensor(
                [
                    dataset._get_indices(
                        qualities_dict.get("cuisine"), dataset.cuisine_vocab
                    )
                ]
            )
            f_idx = torch.tensor(
                [
                    dataset._get_indices(
                        qualities_dict.get("flavor_profile"), dataset.flavor_vocab
                    )
                ]
            )
            t_idx = torch.tensor(
                [
                    dataset._get_indices(
                        qualities_dict.get("texture"), dataset.texture_vocab
                    )
                ]
            )

            i_idx = torch.tensor(
                [
                    dataset._get_indices(
                        qualities_dict.get("ingredients"), dataset.ingred_vocab
                    )
                ]
            )

            # 2. Get Condition Vector
            cond_vector = self.get_condition_vector(c_idx, f_idx, t_idx, i_idx)

            # 3. Sample Z (Random noise)
            # We sample from Normal(0, 1)
            z = torch.randn(1, self.latent_dim)

            # 4. Decode
            recon_x = self.decode(z, cond_vector)

            # 5. Convert to human readable
            return dataset.decode_output(recon_x[0])


def save_model(model, dataset, filepath="recipe_vae.pth"):
    """
    Saves model state, optimizer state, and all dataset vocabularies.
    """
    checkpoint = {
        # 1. Model State
        "model_state_dict": model.state_dict(),
        # 2. Model Hyperparameters (Needed to re-initialize architecture)
        "hyperparameters": {
            "embed_dim": model.embed_dim,
            "latent_dim": model.latent_dim,
            "hidden_dim": model.hidden_dim,
        },
        # 3. Dataset Vocabularies (Crucial for consistent indexing)
        "vocabularies": {
            "ingred_vocab": dataset.ingred_vocab,
            "cuisine_vocab": dataset.cuisine_vocab,
            "flavor_vocab": dataset.flavor_vocab,
            "texture_vocab": dataset.texture_vocab,
        },
    }
    torch.save(checkpoint, filepath)
    print(f"Model and vocabularies saved to {filepath}")


def load_model(filepath, model_class, dataset, device="cpu"):
    """
    Loads a checkpoint and reconstructs the Model and Dataset.
    Returns: (model, dataset)
    """
    checkpoint = torch.load(filepath, map_location=device)

    # 1. Reconstruct Dataset (Empty init, then force-load vocabs)
    # We pass empty data [] because we only need the class for inference mapping
    # dataset = dataset_class(data=[], max_len=5)

    dataset.ingred_vocab = checkpoint["vocabularies"]["ingred_vocab"]
    dataset.cuisine_vocab = checkpoint["vocabularies"]["cuisine_vocab"]
    dataset.flavor_vocab = checkpoint["vocabularies"]["flavor_vocab"]
    dataset.texture_vocab = checkpoint["vocabularies"]["texture_vocab"]

    # Re-create inverse mapping
    dataset.idx_to_ingr = {v: k for k, v in dataset.ingred_vocab.items()}
    dataset.num_ingredients = len(dataset.ingred_vocab)

    # 2. Reconstruct Model
    hp = checkpoint["hyperparameters"]
    model = model_class(
        dataset,
        embed_dim=hp["embed_dim"],
        latent_dim=hp["latent_dim"],
        hidden_dim=hp["hidden_dim"],
        # hp[
        #     "hidden_dim"
        # ],  # You might need to adjust this depending on how you stored hidden_dim logic
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Model loaded successfully.")
    return model, dataset


def print_inference(model, dataset, query_qualities):
    generated_ingredients = model.inference(query_qualities, dataset)
    print(f"Query: {query_qualities}")
    print(f"Model Suggests:")
    suggestions = "\n".join(
        [f" {name}: {score:.4f}" for name, score in generated_ingredients]
    )
    print(suggestions)
    print("-" * 40)


def main():
    # --- EXAMPLE USAGE ---

    # 1. Dummy Data (The snippet you provided)
    # raw_data = [
    #     {
    #         "id": "1d5d2300e1",
    #         "title": "Cumin Crusted Pork",
    #         "flavor_profile": ["savory", "spicy", "sweet", "sour"],
    #         "texture": ["tender", "juicy"],
    #         "cuisine": ["Mediterranean", "Fusion"],
    #         "ingredients": [
    #             "spices, coriander seed",
    #             "salt, table",
    #             "spices, cumin seed",
    #             "pork, fresh, loin",
    #             "oil, olive",
    #             "orange juice, raw",
    #         ],
    #     },
    #     {
    #         "id": "2",
    #         "title": "Szechuan Paneer",
    #         "flavor_profile": ["spicy", "salty"],
    #         "texture": ["soft", "crunchy"],
    #         "cuisine": ["Chinese", "Indian"],  # The combination you want to learn
    #         "ingredients": [
    #             "paneer",
    #             "soy sauce",
    #             "szechuan pepper",
    #             "ginger",
    #             "garlic",
    #             "chili",
    #         ],
    #     },
    # ]

    with open("Data/recipes_attributes_processed.json") as f:
        raw_data = json.load(f)

    # 2. Setup Dataset
    dataset = RecipeDataset(raw_data)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    load_model_flag = True

    if load_model_flag == True:
        model, dataset = load_model("recipe_vae.pth", RecipeCVAE, dataset)
    else:
        # 3. Initialize Model
        model = RecipeCVAE(dataset, embed_dim=16, latent_dim=16, hidden_dim=16)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 4. Training Loop (Brief)
    model.train()

    ingredient_class_weights = dataset.get_ingredient_class_weight()

    # Loss = Reconstruction (BCE) + KL Divergence
    def loss_function(recon_x, x, mu, logvar):
        # BCE = F.binary_cross_entropy(recon_x, x, reduction="sum")
        BCE = F.binary_cross_entropy_with_logits(
            recon_x, x, reduction="sum", pos_weight=ingredient_class_weights
        )
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return BCE + KLD

    def accuracy_function(recon_x, x):
        preds = (torch.sigmoid(recon_x) > 0.5).float()
        correct = (preds == x).float().sum()
        total = x.numel()
        return correct / total

    print("--- Training ---")
    for epoch in range(5):
        total_loss = 0
        total_acc = 0
        for b_ind, (c_idx, f_idx, t_idx, i_idx, x) in enumerate(dataloader):
            optimizer.zero_grad()
            recon_x, mu, logvar = model(c_idx, f_idx, t_idx, i_idx, x)
            loss = loss_function(recon_x, x, mu, logvar)
            if (epoch == 2 or epoch == 49) and b_ind < 5:
                pass
                # breakpoint()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_acc += accuracy_function(recon_x, x).item()
        print(
            f"Epoch {epoch+1}, Loss: {total_loss:.2f} Acc: {total_acc/len(dataloader):.4f}"
        )

    save_model(model, dataset, filepath="recipe_vae.pth")

    query_qualities = {
        "cuisine": ["Indian"],
        "flavor_profile": ["spicy"],
        "texture": [],
        "ingredients": [],
    }
    print_inference(model, dataset, query_qualities)
    # query_qualities['ingredients'].append('spices, cinnamon, ground')
    # print_inference(model, dataset, query_qualities)

    query_qualities = {
        "cuisine": ["Chinese", "Indian"],
        "flavor_profile": ["spicy"],
        "texture": [],
        "ingredients": [],
    }
    print_inference(model, dataset, query_qualities)
    breakpoint()

    query_qualities = {
        "cuisine": ["Indian"],
        "flavor_profile": ["spicy"],
        "texture": [],
        "ingredients": ["spices, chili powder", "wheat flour, white, cake, enriched"],
    }
    print_inference(model, dataset, query_qualities)

    # 5. Inference (The "Fusion" Test)
    # print("\n--- Inference: Sweet Indian + Chinese Fusion ---")
    # query_qualities = {
    #     "cuisine": ["Indian", "Chinese"],
    #     "flavor_profile": ["spicy"],
    #     "texture": [],
    # }
    # print_inference(model, dataset, query_qualities)

    # query_qualities = {
    #     "cuisine": ["Chinese"],
    #     "flavor_profile": ["spicy"],
    #     "texture": [],
    # }
    # print_inference(model, dataset, query_qualities)

    # query_qualities = {
    #     "cuisine": ["American"],
    #     "flavor_profile": ["spicy"],
    #     "texture": [],
    # }
    # print_inference(model, dataset, query_qualities)
