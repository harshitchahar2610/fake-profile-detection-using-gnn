"""Integration tests for FastAPI endpoints."""

import pytest
import torch
from fastapi.testclient import TestClient
from backend.main import app, startup_event


@pytest.fixture(scope="module")
def client():
    """Create test client and trigger startup event."""
    startup_event()
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Test GET /health returns application status and model availability."""
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["dataset_loaded"] is True
    assert data["total_nodes"] == 10199
    assert len(data["available_models"]) > 0


def test_models_endpoint(client):
    """Test GET /api/models returns list of registered models with metadata."""
    res = client.get("/api/models")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    model_names = [m["name"] for m in data]
    assert "graphsage" in model_names
    assert "gcn" in model_names
    assert "random_forest" in model_names


def test_metrics_endpoint(client):
    """Test GET /api/metrics returns real benchmark comparison metrics."""
    res = client.get("/api/metrics")
    assert res.status_code == 200
    data = res.json()
    assert "summary" in data
    assert len(data["summary"]) > 0


def test_accounts_endpoint(client):
    """Test GET /api/accounts returns paginated accounts."""
    res = client.get("/api/accounts?limit=10&offset=0")
    assert res.status_code == 200
    data = res.json()
    assert len(data) == 10
    assert "node_id" in data[0]
    assert "ground_truth_class" in data[0]


def test_account_detail_endpoint(client):
    """Test GET /api/accounts/{node_id} for a valid node."""
    res = client.get("/api/accounts/42")
    assert res.status_code == 200
    data = res.json()
    assert data["node_id"] == 42
    assert "profile_features" in data
    assert "relations_count" in data


def test_predict_endpoint_valid_node(client):
    """Test POST /api/predict/{node_id} with GraphSAGE and Random Forest."""
    for model_name in ["graphsage", "random_forest"]:
        res = client.post("/api/predict/42", json={"model_name": model_name})
        assert res.status_code == 200
        data = res.json()
        assert data["node_id"] == 42
        assert data["predicted_class"] in ["Human", "Bot"]
        assert 0.0 <= data["confidence"] <= 1.0
        assert "probabilities" in data


def test_predict_endpoint_invalid_node(client):
    """Test POST /api/predict/{node_id} returns 404 for non-existent node ID."""
    res = client.post("/api/predict/999999", json={"model_name": "graphsage"})
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


def test_explain_endpoint(client):
    """Test POST /api/explain/{node_id} returns attribution data."""
    res = client.post("/api/explain/42", json={"model_name": "graphsage"})
    assert res.status_code == 200
    data = res.json()
    assert data["node_id"] == 42
    assert "top_features" in data
    assert len(data["top_features"]) > 0
    assert "disclaimer" in data


def test_graph_subgraph_endpoint(client):
    """Test GET /api/graph/{node_id} returns bounded neighborhood."""
    res = client.get("/api/graph/42?max_neighbors=10")
    assert res.status_code == 200
    data = res.json()
    assert data["center_node"] == 42
    assert "nodes" in data
    assert "edges" in data


def test_predict_test_split_account(client):
    """Test inference on a verified account strictly belonging to the test split."""
    from src.data_loader import MGTABDataset
    ds = MGTABDataset("data/raw/MGTAB")
    pyg = ds.get_pyg_data(selected_relations=[0, 1], seed=42)
    test_indices = torch.where(pyg.test_mask)[0].tolist()
    assert len(test_indices) > 0
    test_node_id = test_indices[0]  # First verified test account

    res = client.post(f"/api/predict/{test_node_id}", json={"model_name": "graphsage"})
    assert res.status_code == 200
    data = res.json()
    assert data["node_id"] == test_node_id
    assert data["predicted_class"] in ["Human", "Bot"]
    assert 0.0 <= data["confidence"] <= 1.0


def test_missing_or_invalid_model_checkpoint(client):
    """Test that requesting an unknown or unavailable model returns proper error handling."""
    res = client.post("/api/predict/42", json={"model_name": "non_existent_transformer_model"})
    assert res.status_code in [404, 500]
    assert "unknown model" in res.json()["detail"].lower() or "not found" in res.json()["detail"].lower()


def test_prediction_response_schema(client):
    """Verify strict prediction response fields according to API contract."""
    res = client.post("/api/predict/42", json={"model_name": "gcn"})
    assert res.status_code == 200
    data = res.json()
    required_fields = ["node_id", "model_used", "model_type", "predicted_label", "predicted_class", "confidence", "probabilities", "disclaimer"]
    for field in required_fields:
        assert field in data
    assert data["predicted_label"] in [0, 1]
    assert "Human" in data["probabilities"]
    assert "Bot" in data["probabilities"]
    assert abs(data["probabilities"]["Human"] + data["probabilities"]["Bot"] - 1.0) < 1e-3

