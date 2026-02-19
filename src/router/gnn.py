import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from sentence_transformers import SentenceTransformer
from src.router.base import BaseRouter
from typing import Literal, List, Optional
import os
import pandas as pd
from sklearn.model_selection import train_test_split

class GNN(torch.nn.Module):
    """
    Simple Graph Neural Network for classification.
    """
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNN, self).__init__()
        # Define GNN layers
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index, batch):
        # 1. Obtain node embeddings
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)

        # 2. Readout layer (aggregation)
        x = global_mean_pool(x, batch)  # [batch_size, hidden_channels]

        # 3. Apply a final classifier
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.classifier(x)
        return x

class GNNRouter(BaseRouter):
    """
    Routes queries using a trained GNN model.
    """
    def __init__(self, model_path: Optional[str] = None, embedding_model: str = 'all-MiniLM-L6-v2'):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load embedding model
        print(f"Loading embedding model: {embedding_model}")
        self.embedder = SentenceTransformer(embedding_model)

        # Initialize GNN model structure
        # Dimensions match the training config (384 for all-MiniLM-L6-v2)
        self.gnn = GNN(input_dim=384, hidden_dim=64, output_dim=2).to(self.device)

        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            print("Warning: No GNN model path provided or file not found. Router will be uninitialized.")

    def load_model(self, path: str):
        """
        Loads the trained GNN weights.
        """
        print(f"Loading GNN model from {path}")
        self.gnn.load_state_dict(torch.load(path, map_location=self.device))
        self.gnn.eval()

    def build_graph_from_query(self, query: str) -> Data:
        """
        Converts a single query into a graph structure for the GNN.

        Implementation: Graph with 1 node (self-loop) representing the whole query.
        """
        embedding = self.embedder.encode(query, convert_to_tensor=True).to(self.device)

        # Graph with 1 node
        x = embedding.unsqueeze(0) # [1, 384]
        # Self-loop edge
        edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=self.device)

        return Data(x=x, edge_index=edge_index)

    def route(self, query: str) -> Literal["small", "large"]:
        """
        Predicts which model to use.
        """
        self.gnn.eval()
        data = self.build_graph_from_query(query)
        # Create a batch index for a single graph (all zeros)
        batch = torch.zeros(data.x.size(0), dtype=torch.long, device=self.device)

        with torch.no_grad():
            out = self.gnn(data.x, data.edge_index, batch)
            prob = F.softmax(out, dim=1)
            # Assuming class 1 is "large model", class 0 is "small model"
            prediction = prob.argmax(dim=1).item()

        return "large" if prediction == 1 else "small"

    def train(self, training_data_path: str = "data/arc_easy.csv", epochs: int = 10, batch_size: int = 32, save_path: str = "data/gnn_router.pt"):
        """
        Training loop for the GNN.
        """
        print(f"Loading data from {training_data_path}...")
        try:
            df = pd.read_csv(training_data_path)
        except FileNotFoundError:
            print(f"Error: Data file not found at {training_data_path}")
            return

        # Generate synthetic labels based on heuristic:
        # 1 ("large") if len(query) > 100, else 0 ("small")
        # Combining question text for length calculation
        # The CSV has 'text' column based on previous exploration
        queries = df['text'].tolist()
        labels = [1 if len(q) > 100 else 0 for q in queries]

        print(f"Prepared {len(queries)} examples.")
        print(f"Label distribution: {sum(labels)} large, {len(labels)-sum(labels)} small")

        # Create Graph Data objects
        data_list = []
        for query, label in zip(queries, labels):
            data = self.build_graph_from_query(query)
            data.y = torch.tensor([label], dtype=torch.long, device=self.device)
            data_list.append(data)

        # Train/Test split
        train_data, val_data = train_test_split(data_list, test_size=0.2, random_state=42)

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

        optimizer = torch.optim.Adam(self.gnn.parameters(), lr=0.01)
        criterion = torch.nn.CrossEntropyLoss()

        print("Starting training...")
        self.gnn.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()

                out = self.gnn(batch.x, batch.edge_index, batch.batch)
                loss = criterion(out, batch.y)

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch.num_graphs
                pred = out.argmax(dim=1)
                correct += int((pred == batch.y).sum())
                total += batch.num_graphs

            train_acc = correct / total
            avg_loss = total_loss / total

            # Validation
            self.gnn.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(self.device)
                    out = self.gnn(batch.x, batch.edge_index, batch.batch)
                    pred = out.argmax(dim=1)
                    val_correct += int((pred == batch.y).sum())
                    val_total += batch.num_graphs
            val_acc = val_correct / val_total
            self.gnn.train()

            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        # Save model
        print(f"Saving model to {save_path}")
        torch.save(self.gnn.state_dict(), save_path)
