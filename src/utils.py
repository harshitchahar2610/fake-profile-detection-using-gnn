"""Utility functions for Fake Profile GNN detection system."""

import os
import random
import json
import yaml
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        # Check parent directories if called from a subfolder
        parent = os.path.join("..", config_path)
        if os.path.exists(parent):
            config_path = parent
        else:
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(preferred: str = "auto") -> torch.device:
    """Get the optimal torch device (CUDA > MPS > CPU)."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if preferred == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if preferred == "cpu":
        return torch.device("cpu")
    
    # Auto-detection
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_mask(indices, total_nodes: int) -> torch.Tensor:
    """Convert an index list/array/range into a boolean torch mask tensor."""
    mask = torch.zeros(total_nodes, dtype=torch.bool)
    mask[list(indices)] = True
    return mask


def save_json(data: dict, file_path: str):
    """Save dictionary to JSON with indentation and parent directory creation."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(file_path: str) -> dict:
    """Load dictionary from JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

