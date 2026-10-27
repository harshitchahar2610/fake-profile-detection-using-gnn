"""Pydantic schemas for request validation and response serialization."""

from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    dataset_loaded: bool
    total_nodes: int
    available_models: List[str]
    device: str


class ModelInfo(BaseModel):
    name: str
    display_name: str
    type: str  # "Feature-Only" or "Graph-GNN"
    description: str
    checkpoint_available: bool
    macro_f1: Optional[str] = None
    accuracy: Optional[str] = None


class MetricsResponse(BaseModel):
    summary: List[Dict[str, Any]]
    dataset_homophily: Optional[Dict[str, Any]] = None


class AccountSummary(BaseModel):
    node_id: int
    ground_truth_label: Optional[int] = None
    ground_truth_class: Optional[str] = None
    followers_count: Optional[float] = None
    friends_count: Optional[float] = None
    verified: Optional[bool] = None


class AccountDetail(BaseModel):
    node_id: int
    ground_truth_label: int
    ground_truth_class: str
    profile_features: Dict[str, Union[float, int, str, bool]]
    degree: int
    relations_count: Dict[str, int]


class PredictionRequest(BaseModel):
    model_name: Optional[str] = "graphsage"


class PredictionResponse(BaseModel):
    node_id: int
    model_used: str
    model_type: str
    predicted_label: int  # 0 = Human, 1 = Bot
    predicted_class: str  # "Human" or "Bot"
    confidence: float
    probabilities: Dict[str, float]
    disclaimer: str = (
        "Statistical model output probability. High confidence indicates strong alignment "
        "with benchmark behavioral patterns, not an absolute guarantee of account status."
    )


class GraphNode(BaseModel):
    id: int
    is_target: bool
    class_name: Optional[str] = None
    predicted_class: Optional[str] = None
    verified: bool = False
    followers_norm: float = 0.0
    friends_norm: float = 0.0


class GraphEdge(BaseModel):
    source: int
    target: int
    relation_id: int
    relation_type: str


class SubgraphResponse(BaseModel):
    center_node: int
    total_nodes: int
    total_edges: int
    nodes: List[GraphNode]
    edges: List[GraphEdge]


class ExplanationResponse(BaseModel):
    node_id: int
    model_used: str
    predicted_class: str
    confidence: float
    method: str
    top_features: List[Dict[str, Any]]
    influential_neighbors: Optional[List[Dict[str, Any]]] = None
    disclaimer: str

