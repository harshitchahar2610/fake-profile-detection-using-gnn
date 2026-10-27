"""GraphSAGE for Fake Profile / Bot Detection."""

import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGE(nn.Module):
    """Multi-layer GraphSAGE network."""

    def __init__(
        self,
        in_dim: int = 788,
        hidden_dim: int = 128,
        out_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3,
        aggr: str = "mean"
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.aggr = aggr

        self.convs = nn.ModuleList()
        # Input layer
        self.convs.append(SAGEConv(in_dim, hidden_dim, aggr=aggr))
        
        # Intermediate layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggr))
        
        # Output layer
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_dim, out_dim, aggr=aggr))
        else:
            self.convs[0] = SAGEConv(in_dim, out_dim, aggr=aggr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_embeddings: bool = False
    ) -> torch.Tensor:
        """Forward pass through GraphSAGE layers."""
        embeddings = None
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
                embeddings = x
        
        if return_embeddings:
            return x, embeddings
        return x

    def predict_proba(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute softmax probability distribution over classes."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index)
            return F.softmax(logits, dim=-1)

    def save_checkpoint(self, path: str):
        """Save model state dict and architecture parameters."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "aggr": self.aggr,
            "architecture": "GraphSAGE"
        }, path)

    @classmethod
    def load_checkpoint(cls, path: str, map_location: str = "cpu") -> "GraphSAGE":
        """Load model from saved checkpoint."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found at: {path}")
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(
            in_dim=checkpoint["in_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            out_dim=checkpoint["out_dim"],
            num_layers=checkpoint["num_layers"],
            dropout=checkpoint["dropout"],
            aggr=checkpoint.get("aggr", "mean")
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return model

