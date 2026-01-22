import torch


class GNNTrainer:
    def __init__(self, model, dataloader):
        self.model = model
        self.dataloader = dataloader
        self.cur_epoch = 0

        self.setOptimizer()

    def setOptimizer(self, lr=0.01):
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def compute_loss(self, pred, edge_label):
        # if self.cur_epoch == 12:
        #     breakpoint()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, edge_label)
        return loss

    def compute_accuracy(self, pred, edge_label):
        pred_labels = (pred > 0).float()
        correct = (pred_labels == edge_label).sum().item()
        accuracy = correct / edge_label.size(0)
        return accuracy

    def train(self, epochs=10):
        self.model.train()
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            self.cur_epoch = epoch
            total_loss = 0
            total_acc = 0
            for batch in self.dataloader:
                # breakpoint()
                edge_type = ("recipe", "has", "ingredients")
                out = self.model(
                    batch,
                    target_edge_type=edge_type,
                    edge_label_index=batch[edge_type].edge_label_index,
                )
                loss = self.compute_loss(out, batch[edge_type].edge_label)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                total_acc += self.compute_accuracy(out, batch[edge_type].edge_label)

            avg_loss = total_loss / len(self.dataloader)
            avg_acc = total_acc / len(self.dataloader)
            print(f"Average Loss: {avg_loss:.4f}")
            print(f"Average Accuracy: {avg_acc:.4f}")

    def evaluate(self):
        # self.model.eval()
        # for
        pass
