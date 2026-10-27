"""Graph query and neighborhood extraction service."""

from typing import Dict, Any, List
import numpy as np
import torch

from src.data_loader import MGTABDataset, EDGE_RELATIONS


class GraphService:
    """Provides network statistics and neighborhood subgraphs for visualization."""

    def __init__(self, dataset: MGTABDataset):
        self.dataset = dataset

    def get_account_detail(self, node_id: int) -> Dict[str, Any]:
        """Fetch detailed profile attributes and relation counts for an account."""
        profile = self.dataset.get_node_profile(node_id)

        # Count relation breakdown
        src, dst = self.dataset.edge_index[0], self.dataset.edge_index[1]
        incident = (src == node_id) | (dst == node_id)
        incident_types = self.dataset.edge_type[incident].numpy()

        rel_counts = {}
        for r_id, r_name in EDGE_RELATIONS.items():
            rel_counts[r_name] = int(np.sum(incident_types == r_id))

        return {
            "node_id": node_id,
            "ground_truth_label": profile["label_bot"],
            "ground_truth_class": profile["class_name"],
            "profile_features": profile,
            "degree": int(np.sum(incident.numpy())),
            "relations_count": rel_counts
        }

    def get_neighborhood_subgraph(
        self,
        node_id: int,
        max_neighbors: int = 25
    ) -> Dict[str, Any]:
        """Extract a bounded neighborhood subgraph for front-end graph rendering."""
        return self.dataset.get_neighborhood(node_id=node_id, max_neighbors=max_neighbors)

