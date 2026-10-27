"""Prediction and explainability execution service."""

from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from src.data_loader import MGTABDataset
from backend.services.model_service import ModelService
from src.explain import explain_feature_importance_baseline, explain_node_gnn


class PredictionService:
    """Performs inference and generates model explanations for accounts."""

    def __init__(self, dataset: MGTABDataset, model_service: ModelService):
        self.dataset = dataset
        self.model_service = model_service

    def predict_account(self, node_id: int, model_name: str = "graphsage") -> Dict[str, Any]:
        """Run model prediction on a specific account node."""
        if node_id < 0 or node_id >= self.dataset.num_nodes:
            raise IndexError(f"Node ID {node_id} is out of bounds (0 <= id < {self.dataset.num_nodes})")

        model, preprocessor, model_type = self.model_service.load_model_and_preprocessor(model_name)

        if model_type == "baseline":
            # Feature-only model
            feat = self.dataset.features[node_id:node_id+1]
            scaled = preprocessor.transform(feat).numpy()
            probs = model.predict_proba(scaled)[0]
            pred_label = int(np.argmax(probs))
            confidence = float(probs[pred_label])

            return {
                "node_id": node_id,
                "model_used": model_name,
                "model_type": "Feature-Only",
                "predicted_label": pred_label,
                "predicted_class": "Bot" if pred_label == 1 else "Human",
                "confidence": round(confidence, 4),
                "probabilities": {
                    "Human": round(float(probs[0]), 4),
                    "Bot": round(float(probs[1]), 4)
                }
            }
        else:
            # GNN model
            pyg_data = self.dataset.get_pyg_data(selected_relations=[0, 1])
            scaled_x = preprocessor.transform(pyg_data.x)

            model.eval()
            with torch.no_grad():
                if "rgcn" in model_name.lower():
                    logits = model(scaled_x, pyg_data.edge_index, pyg_data.edge_type)
                else:
                    logits = model(scaled_x, pyg_data.edge_index)

                probs = F.softmax(logits[node_id], dim=-1).cpu().numpy()
                pred_label = int(np.argmax(probs))
                confidence = float(probs[pred_label])

            return {
                "node_id": node_id,
                "model_used": model_name,
                "model_type": "Graph-GNN",
                "predicted_label": pred_label,
                "predicted_class": "Bot" if pred_label == 1 else "Human",
                "confidence": round(confidence, 4),
                "probabilities": {
                    "Human": round(float(probs[0]), 4),
                    "Bot": round(float(probs[1]), 4)
                }
            }

    def explain_account(self, node_id: int, model_name: str = "graphsage") -> Dict[str, Any]:
        """Generate attribution explanations for a specific account node."""
        if node_id < 0 or node_id >= self.dataset.num_nodes:
            raise IndexError(f"Node ID {node_id} is out of bounds.")

        model, preprocessor, model_type = self.model_service.load_model_and_preprocessor(model_name)

        if model_type == "baseline":
            feat = self.dataset.features[node_id:node_id+1]
            scaled = preprocessor.transform(feat).numpy()[0]
            pred_info = self.predict_account(node_id, model_name)
            explanation = explain_feature_importance_baseline(model, scaled, top_k=8)

            return {
                "node_id": node_id,
                "model_used": model_name,
                "predicted_class": pred_info["predicted_class"],
                "confidence": pred_info["confidence"],
                "method": explanation["method"],
                "top_features": explanation["top_features"],
                "influential_neighbors": [],
                "disclaimer": explanation["disclaimer"]
            }
        else:
            pyg_data = self.dataset.get_pyg_data(selected_relations=[0, 1])
            scaled_x = preprocessor.transform(pyg_data.x)

            explanation = explain_node_gnn(
                model=model,
                x=scaled_x,
                edge_index=pyg_data.edge_index,
                edge_type=pyg_data.edge_type if "rgcn" in model_name.lower() else None,
                target_node_id=node_id,
                top_k_features=6,
                top_k_edges=5
            )

            return {
                "node_id": node_id,
                "model_used": model_name,
                "predicted_class": explanation["predicted_class"],
                "confidence": explanation["confidence"],
                "method": explanation["method"],
                "top_features": explanation["top_features"],
                "influential_neighbors": explanation["influential_neighbors"],
                "disclaimer": explanation["disclaimer"]
            }

