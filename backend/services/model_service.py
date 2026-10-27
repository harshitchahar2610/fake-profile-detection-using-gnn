"""Model loader and registry service."""

import os
from typing import Dict, Any, Optional
import torch

from src.models.baselines import BaselineModels
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.models.rgcn import RGCN
from src.preprocessing import FeaturePreprocessor
from src.utils import load_json, get_device

CHECKPOINT_MAP = {
    "graphsage": ("graphsage_best.pt", "gnn", "GraphSAGE"),
    "gcn": ("gcn_best.pt", "gnn", "GCN"),
    "rgcn": ("rgcn_best.pt", "gnn", "RGCN"),
    "random_forest": ("random_forest_best.joblib", "baseline", "Random Forest"),
    "logistic_regression": ("logistic_regression_best.joblib", "baseline", "Logistic Regression"),
    "gradient_boosting": ("gradient_boosting_best.joblib", "baseline", "Gradient Boosting")
}


class ModelService:
    """Manages model checkpoints, preprocessors, and inference execution."""

    def __init__(self, checkpoints_dir: str = "models/checkpoints", metrics_dir: str = "results/metrics"):
        self.checkpoints_dir = checkpoints_dir
        self.metrics_dir = metrics_dir
        self.device = get_device("cpu")  # CPU by default for backend stability
        self._cached_models: Dict[str, Any] = {}
        self._cached_preprocessors: Dict[str, FeaturePreprocessor] = {}

    def get_available_models(self) -> Dict[str, Dict[str, Any]]:
        """List all supported models, their types, and checkpoint availability."""
        metrics_file = os.path.join(self.metrics_dir, "model_comparison.json")
        summary_metrics = {}
        if os.path.exists(metrics_file):
            try:
                data = load_json(metrics_file)
                for item in data:
                    key = item["Model"].lower()
                    summary_metrics[key] = item
            except Exception:
                pass

        available = {}
        for key, (filename, m_type, display_name) in CHECKPOINT_MAP.items():
            ckpt_path = os.path.join(self.checkpoints_dir, filename)
            exists = os.path.exists(ckpt_path)
            metric = summary_metrics.get(key, {})
            available[key] = {
                "name": key,
                "display_name": display_name,
                "type": "Graph-GNN" if m_type == "gnn" else "Feature-Only",
                "checkpoint_available": exists,
                "checkpoint_path": ckpt_path if exists else None,
                "macro_f1": metric.get("Macro-F1", "N/A"),
                "accuracy": metric.get("Accuracy", "N/A"),
                "description": (
                    f"2-Layer {display_name} operating on full multi-relational graph topology"
                    if m_type == "gnn" else
                    f"{display_name} trained strictly on 20 profile metadata features"
                )
            }
        return available

    def load_model_and_preprocessor(self, model_name: str):
        """Load and cache model checkpoint and matching preprocessor."""
        key = model_name.lower().replace("-", "_")
        if key not in CHECKPOINT_MAP:
            raise ValueError(f"Unknown model: {model_name}. Supported: {list(CHECKPOINT_MAP.keys())}")

        if key in self._cached_models:
            return self._cached_models[key], self._cached_preprocessors[key], CHECKPOINT_MAP[key][1]

        filename, m_type, _ = CHECKPOINT_MAP[key]
        ckpt_path = os.path.join(self.checkpoints_dir, filename)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint for {model_name} not found at {ckpt_path}. "
                "Ensure experiments have been executed via `python src/experiments.py`."
            )

        if ckpt_path.endswith(".pt"):
            prep_path = ckpt_path[:-3] + "_preprocessor.joblib"
        elif ckpt_path.endswith(".joblib"):
            prep_path = ckpt_path[:-7] + "_preprocessor.joblib"
        else:
            prep_path = ckpt_path + "_preprocessor.joblib"

        if not os.path.exists(prep_path):
            raise FileNotFoundError(f"Preprocessor artifact not found at {prep_path}.")

        preprocessor = FeaturePreprocessor.load(prep_path)

        if m_type == "gnn":
            if key == "gcn":
                model = GCN.load_checkpoint(ckpt_path, map_location="cpu")
            elif key == "graphsage":
                model = GraphSAGE.load_checkpoint(ckpt_path, map_location="cpu")
            elif key == "rgcn":
                model = RGCN.load_checkpoint(ckpt_path, map_location="cpu")
            model.eval()
        else:
            model = BaselineModels.load_model(ckpt_path)

        self._cached_models[key] = model
        self._cached_preprocessors[key] = preprocessor
        return model, preprocessor, m_type
