"""Unit and integration tests for MGTAB dataset loader and preprocessing."""

import pytest
import torch
import numpy as np
from src.data_loader import MGTABDataset, PROFILE_FEATURE_NAMES, EDGE_RELATIONS
from src.preprocessing import FeaturePreprocessor


@pytest.fixture(scope="module")
def dataset():
    """Load real MGTAB dataset."""
    return MGTABDataset(raw_dir="data/raw/MGTAB")


def test_dataset_dimensions(dataset):
    """Verify official MGTAB dimensions: 10,199 nodes, 788 features."""
    assert dataset.num_nodes == 10199
    assert dataset.feature_dim == 788
    assert dataset.features.shape == (10199, 788)
    assert dataset.labels_bot.shape == (10199,)
    assert dataset.edge_index.shape[0] == 2
    assert dataset.edge_type.shape[0] == dataset.edge_index.shape[1]


def test_label_mapping(dataset):
    """Verify binary bot detection classes: 0 = Human, 1 = Bot."""
    unique_labels = torch.unique(dataset.labels_bot).tolist()
    assert sorted(unique_labels) == [0, 1]
    
    bincount = torch.bincount(dataset.labels_bot)
    assert bincount[0].item() == 7451  # Humans
    assert bincount[1].item() == 2748  # Bots


def test_split_integrity(dataset):
    """Verify stratified split proportions and mutually disjoint masks."""
    pyg = dataset.get_pyg_data(selected_relations=[0, 1], seed=42)
    
    train_count = pyg.train_mask.sum().item()
    val_count = pyg.val_mask.sum().item()
    test_count = pyg.test_mask.sum().item()

    assert train_count == 7139  # 70%
    assert val_count == 2040    # 20%
    assert test_count == 1020   # 10%
    assert train_count + val_count + test_count == 10199

    # Check zero overlap
    overlap = (pyg.train_mask & pyg.val_mask) | (pyg.train_mask & pyg.test_mask) | (pyg.val_mask & pyg.test_mask)
    assert overlap.sum().item() == 0


def test_preprocessor_fitting(dataset):
    """Ensure preprocessor fits strictly on training split and does not leak test statistics."""
    pyg = dataset.get_pyg_data(selected_relations=[0, 1], seed=42)
    preprocessor = FeaturePreprocessor(use_profile_only=True)
    
    scaled = preprocessor.fit_transform(pyg.x, pyg.train_mask)
    assert scaled.shape == (10199, 20)
    
    # Train set should have approx 0 mean and 1 std
    train_mean = scaled[pyg.train_mask].mean(dim=0)
    assert torch.allclose(train_mean, torch.zeros_like(train_mean), atol=1e-3)


def test_neighborhood_subgraph(dataset):
    """Test neighborhood subgraph generation for visualization."""
    subgraph = dataset.get_neighborhood(node_id=10, max_neighbors=15)
    assert subgraph["center_node"] == 10
    assert len(subgraph["nodes"]) <= 16  # center + max 15 neighbors
    assert len(subgraph["edges"]) > 0

