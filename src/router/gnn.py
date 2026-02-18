import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch
from sentence_transformers import SentenceTransformer
from src.router.base import BaseRouter
from typing import Literal, List, Optional
import os

class GNN(torch.nn.Module):
    """
    Simple Graph Neural Network for classification.
    """
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNN, self).__init__()
        # TODO: Define your GNN layers here (e.g., GCNConv, GATConv)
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
        # TODO: These dimensions should match the training config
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

        TODO: Implement the logic to construct a graph.
        - Option A: Each word is a node (dependency parse tree).
        - Option B: The query is a node in a k-NN graph of historical queries.

        For the prompt description ("k-NN graph of similar queries"),
        this method would need access to a vector store or index of historical queries.

        Here is a placeholder that treats the query as a single node with its embedding.
        """
        embedding = self.embedder.encode(query, convert_to_tensor=True).to(self.device)

        # Placeholder: Graph with 1 node (self-loop)
        x = embedding.unsqueeze(0) # [1, 384]
        edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=self.device)

        return Data(x=x, edge_index=edge_index)

    def route(self, query: str) -> Literal["small", "large"]:
        """
        Predicts which model to use.
        """
        data = self.build_graph_from_query(query)
        batch = torch.zeros(data.x.size(0), dtype=torch.long, device=self.device) # Batch index for single graph

        with torch.no_grad():
            out = self.gnn(data.x, data.edge_index, batch)
            prob = F.softmax(out, dim=1)
            # Assuming class 1 is "large model", class 0 is "small model"
            prediction = prob.argmax(dim=1).item()

        return "large" if prediction == 1 else "small"

    def train(self, training_data):
        """
        TODO: Implement the training loop for the GNN.
        """
        pass
