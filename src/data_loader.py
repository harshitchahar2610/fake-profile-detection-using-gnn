"""Data loader for MGTAB (Multi-Relational Graph-Based Twitter Account Detection Benchmark)."""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split

# Human-readable edge relation labels defined in official MGTAB benchmark
EDGE_RELATIONS: Dict[int, str] = {
    0: "followers",
    1: "friends",
    2: "mention",
    3: "reply",
    4: "quoted",
    5: "url",
    6: "hashtag"
}

# 20 Interpretable Profile Features mapped from MGTAB Standardization
PROFILE_FEATURE_NAMES: List[str] = [
    "default_profile",
    "default_profile_image",
    "verified",
    "created_at_normalized",
    "geo_enabled",
    "screen_name_length_normalized",
    "followers_count_normalized",
    "friends_count_normalized",
    "protected",
    "statuses_count_normalized",
    "description_length_normalized",
    "has_url",
    "has_location",
    "profile_use_background_image",
    "favourites_count_normalized",
    "contributors_enabled",
    "is_translator",
    "listed_count_normalized",
    "has_extended_profile",
    "followers_friends_ratio_normalized"
]


class MGTABDataset:
    """Loader and manager for MGTAB graph and node features."""

    def __init__(self, raw_dir: str = "data/raw/MGTAB"):
        self.raw_dir = raw_dir
        self.edge_index: Optional[torch.Tensor] = None
        self.edge_type: Optional[torch.Tensor] = None
        self.edge_weight: Optional[torch.Tensor] = None
        self.features: Optional[torch.Tensor] = None
        self.labels_bot: Optional[torch.Tensor] = None
        self.labels_stance: Optional[torch.Tensor] = None
        self.num_nodes: int = 0
        self.feature_dim: int = 0
        self._load_raw()

    def _load_raw(self):
        """Load raw PyTorch tensor files from disk."""
        if not os.path.exists(self.raw_dir):
            raise FileNotFoundError(
                f"MGTAB raw directory not found at '{self.raw_dir}'. "
                "Ensure data is downloaded and unzipped into data/raw/MGTAB."
            )

        edge_index_raw = torch.load(os.path.join(self.raw_dir, "edge_index.pt"), weights_only=False)
        self.edge_index = torch.tensor(edge_index_raw, dtype=torch.int64) if not isinstance(edge_index_raw, torch.Tensor) else edge_index_raw.long()

        edge_type_raw = torch.load(os.path.join(self.raw_dir, "edge_type.pt"), weights_only=False)
        self.edge_type = torch.tensor(edge_type_raw, dtype=torch.int64) if not isinstance(edge_type_raw, torch.Tensor) else edge_type_raw.long()

        edge_weight_raw = torch.load(os.path.join(self.raw_dir, "edge_weight.pt"), weights_only=False)
        self.edge_weight = torch.tensor(edge_weight_raw, dtype=torch.float32) if not isinstance(edge_weight_raw, torch.Tensor) else edge_weight_raw.float()

        features_raw = torch.load(os.path.join(self.raw_dir, "features.pt"), weights_only=False)
        self.features = torch.tensor(features_raw, dtype=torch.float32) if not isinstance(features_raw, torch.Tensor) else features_raw.float()

        labels_bot_raw = torch.load(os.path.join(self.raw_dir, "labels_bot.pt"), weights_only=False)
        self.labels_bot = torch.tensor(labels_bot_raw, dtype=torch.int64) if not isinstance(labels_bot_raw, torch.Tensor) else labels_bot_raw.long()

        labels_stance_raw = torch.load(os.path.join(self.raw_dir, "labels_stance.pt"), weights_only=False)
        self.labels_stance = torch.tensor(labels_stance_raw, dtype=torch.int64) if not isinstance(labels_stance_raw, torch.Tensor) else labels_stance_raw.long()

        self.num_nodes = self.features.shape[0]
        self.feature_dim = self.features.shape[1]

    def get_pyg_data(
        self,
        task: str = "bot",
        selected_relations: Optional[List[int]] = None,
        seed: int = 42,
        train_ratio: float = 0.70,
        val_ratio: float = 0.20,
        test_ratio: float = 0.10
    ) -> Data:
        """Create a PyTorch Geometric Data object with filtered relations and stratified splits."""
        y = self.labels_bot if task == "bot" else self.labels_stance

        # Edge relation filtering
        if selected_relations is not None and len(selected_relations) > 0:
            mask = torch.zeros(self.edge_type.shape[0], dtype=torch.bool)
            for rel in selected_relations:
                mask = mask | (self.edge_type == rel)
            
            sub_edge_index = self.edge_index[:, mask]
            sub_edge_type = self.edge_type[mask]
            sub_edge_weight = self.edge_weight[mask]

            # Remap edge_type to contiguous integers 0..k-1 for RGCN layer compatibility
            rel_map = {orig: idx for idx, orig in enumerate(sorted(selected_relations))}
            remapped_edge_type = torch.tensor([rel_map[r.item()] for r in sub_edge_type], dtype=torch.int64)
        else:
            sub_edge_index = self.edge_index
            sub_edge_type = self.edge_type
            sub_edge_weight = self.edge_weight
            remapped_edge_type = self.edge_type

        # Stratified split generation
        train_mask, val_mask, test_mask = self.create_stratified_masks(
            labels=y.numpy(),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed
        )

        data = Data(
            x=self.features,
            edge_index=sub_edge_index,
            edge_type=remapped_edge_type,
            edge_weight=sub_edge_weight,
            y=y
        )
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        data.raw_edge_type = sub_edge_type
        return data

    def create_stratified_masks(
        self,
        labels: np.ndarray,
        train_ratio: float = 0.70,
        val_ratio: float = 0.20,
        test_ratio: float = 0.10,
        seed: int = 42
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create reproducible stratified train, validation, and test boolean masks."""
        indices = np.arange(self.num_nodes)
        
        # Split train vs (val + test)
        val_test_ratio = val_ratio + test_ratio
        train_idx, val_test_idx, _, y_val_test = train_test_split(
            indices,
            labels,
            test_size=val_test_ratio,
            stratify=labels,
            random_state=seed
        )

        # Split val vs test proportionally
        test_proportion = test_ratio / val_test_ratio
        val_idx, test_idx = train_test_split(
            val_test_idx,
            test_size=test_proportion,
            stratify=y_val_test,
            random_state=seed
        )

        train_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(self.num_nodes, dtype=torch.bool)

        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        return train_mask, val_mask, test_mask

    def get_node_profile(self, node_id: int) -> Dict[str, Union[float, int, str]]:
        """Return human-readable profile features for a given node index."""
        if node_id < 0 or node_id >= self.num_nodes:
            raise IndexError(f"Node ID {node_id} is out of bounds (0 <= id < {self.num_nodes})")

        node_feat = self.features[node_id].numpy()
        profile: Dict[str, Union[float, int, str]] = {
            "node_id": node_id,
            "label_bot": int(self.labels_bot[node_id].item()),
            "class_name": "Bot" if self.labels_bot[node_id].item() == 1 else "Human"
        }

        # Extract the 20 profile features
        for i, name in enumerate(PROFILE_FEATURE_NAMES):
            val = float(node_feat[i])
            profile[name] = round(val, 4)

        # Add text embedding summary (norm and mean)
        text_emb = node_feat[20:]
        profile["text_embedding_dim"] = len(text_emb)
        profile["text_embedding_l2_norm"] = round(float(np.linalg.norm(text_emb)), 4)
        profile["text_embedding_mean"] = round(float(np.mean(text_emb)), 4)

        return profile

    def get_neighborhood(
        self,
        node_id: int,
        max_hops: int = 1,
        max_neighbors: int = 25
    ) -> Dict:
        """Extract a bounded 1-hop or 2-hop neighborhood subgraph for graph visualization."""
        if node_id < 0 or node_id >= self.num_nodes:
            raise IndexError(f"Node ID {node_id} out of bounds.")

        src, dst = self.edge_index[0], self.edge_index[1]
        
        # Find neighbors where node_id is source or target
        mask = (src == node_id) | (dst == node_id)
        sub_src = src[mask]
        sub_dst = dst[mask]
        sub_types = self.edge_type[mask]

        # Collect unique neighbors
        neighbor_nodes = set()
        edges = []
        
        for s, d, t in zip(sub_src.tolist(), sub_dst.tolist(), sub_types.tolist()):
            other = d if s == node_id else s
            neighbor_nodes.add(other)
            edges.append({
                "source": s,
                "target": d,
                "relation_id": t,
                "relation_type": EDGE_RELATIONS.get(t, f"rel_{t}")
            })
            if len(neighbor_nodes) >= max_neighbors:
                break

        # Filter edges to only keep nodes in the bounded set
        active_nodes = {node_id}.union(neighbor_nodes)
        filtered_edges = [
            e for e in edges if e["source"] in active_nodes and e["target"] in active_nodes
        ]

        # Prepare node metadata list
        nodes_list = []
        for nid in active_nodes:
            is_center = (nid == node_id)
            nodes_list.append({
                "id": nid,
                "is_target": is_center,
                "label_bot": int(self.labels_bot[nid].item()),
                "class_name": "Bot" if self.labels_bot[nid].item() == 1 else "Human",
                "verified": bool(self.features[nid, 2].item() > 0.5),
                "followers_norm": round(float(self.features[nid, 6].item()), 3),
                "friends_norm": round(float(self.features[nid, 7].item()), 3)
            })

        return {
            "center_node": node_id,
            "total_nodes": len(nodes_list),
            "total_edges": len(filtered_edges),
            "nodes": nodes_list,
            "edges": filtered_edges
        }

