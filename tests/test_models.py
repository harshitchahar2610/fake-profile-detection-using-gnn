"""Unit tests for GNN and baseline models, output shapes, and metric calculations."""

import pytest
import torch
import numpy as np
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.models.rgcn import RGCN
from src.models.baselines import BaselineModels
from src.evaluate import compute_all_metrics


@pytest.fixture
def synthetic_graph_fixture():
    """Synthetic graph fixture for fast unit testing of forward pass shapes only."""
    num_nodes = 50
    feat_dim = 64
    x = torch.randn(num_nodes, feat_dim)
    # Synthetic ring edges
    src = torch.arange(num_nodes)
    dst = (src + 1) % num_nodes
    edge_index = torch.stack([src, dst], dim=0)
    edge_type = torch.randint(0, 2, (num_nodes,))
    return x, edge_index, edge_type


def test_gcn_output_shape(synthetic_graph_fixture):
    """Test GCN model forward pass produces valid binary logits [num_nodes, 2]."""
    x, edge_index, _ = synthetic_graph_fixture
    model = GCN(in_dim=64, hidden_dim=32, out_dim=2, num_layers=2)
    logits = model(x, edge_index)
    assert logits.shape == (50, 2)
    probs = model.predict_proba(x, edge_index)
    assert probs.shape == (50, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(50), atol=1e-5)


def test_graphsage_output_shape(synthetic_graph_fixture):
    """Test GraphSAGE forward pass produces valid binary logits [num_nodes, 2]."""
    x, edge_index, _ = synthetic_graph_fixture
    model = GraphSAGE(in_dim=64, hidden_dim=32, out_dim=2, num_layers=2)
    logits = model(x, edge_index)
    assert logits.shape == (50, 2)


def test_rgcn_output_shape(synthetic_graph_fixture):
    """Test RGCN forward pass with edge types produces valid binary logits."""
    x, edge_index, edge_type = synthetic_graph_fixture
    model = RGCN(in_dim=64, hidden_dim=32, out_dim=2, num_relations=2, num_layers=2)
    logits = model(x, edge_index, edge_type)
    assert logits.shape == (50, 2)


def test_baseline_models():
    """Test scikit-learn baseline model instantiation and prediction shapes."""
    X = np.random.randn(100, 20)
    y = np.random.randint(0, 2, size=100)

    for m_name in ["lr", "rf", "gb"]:
        clf = BaselineModels.get_model(m_name, random_state=42)
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.shape == (100,)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)
            assert probs.shape == (100, 2)


def test_metric_computation():
    """Verify calculation of accuracy, F1, ROC-AUC, and confusion matrix."""
    y_true = np.array([0, 1, 0, 1, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 0, 0, 1, 1])
    y_prob = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.6, 0.4], # false negative
        [0.7, 0.3],
        [0.9, 0.1],
        [0.3, 0.7],
        [0.1, 0.9]
    ])

    metrics = compute_all_metrics(y_true, y_pred, y_prob)
    assert "accuracy" in metrics
    assert "f1_bot" in metrics
    assert "macro_f1" in metrics
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert metrics["confusion_matrix"]["true_positives"] == 3
    assert metrics["confusion_matrix"]["false_negatives"] == 1


def test_training_small_real_subset():
    """Test training loop executes cleanly on a small subset of real data without errors."""
    from src.data_loader import MGTABDataset
    from src.train import train_gnn_model

    ds = MGTABDataset(raw_dir="data/raw/MGTAB")
    pyg_data = ds.get_pyg_data(selected_relations=[0, 1], seed=42)

    # Subsample 150 real nodes for smoke test
    subset_mask = torch.zeros(pyg_data.num_nodes, dtype=torch.bool)
    subset_mask[:150] = True
    
    # Filter edges between subset nodes
    src, dst = pyg_data.edge_index
    sub_edge_mask = (src < 150) & (dst < 150)
    
    from torch_geometric.data import Data
    subset_pyg = Data(
        x=pyg_data.x[:150],
        edge_index=pyg_data.edge_index[:, sub_edge_mask],
        y=pyg_data.y[:150]
    )
    subset_pyg.train_mask = torch.zeros(150, dtype=torch.bool)
    subset_pyg.train_mask[:100] = True
    subset_pyg.val_mask = torch.zeros(150, dtype=torch.bool)
    subset_pyg.val_mask[100:130] = True
    subset_pyg.test_mask = torch.zeros(150, dtype=torch.bool)
    subset_pyg.test_mask[130:] = True

    model, metrics, run_data = train_gnn_model(
        model_name="gcn",
        data=subset_pyg,
        config={"hidden_dim": 32, "num_layers": 2, "dropout": 0.2},
        epochs=3,
        lr=0.01,
        patience=2
    )

    assert model is not None
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert len(run_data["history"]["train_loss"]) > 0

