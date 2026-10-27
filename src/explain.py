"""Model explainability methods for bot detection predictions."""

from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from src.data_loader import PROFILE_FEATURE_NAMES, EDGE_RELATIONS


def explain_feature_importance_baseline(
    model: Any,
    feature_vector: np.ndarray,
    top_k: int = 8
) -> Dict[str, Any]:
    """Compute local feature contribution using linear weights or global tree importances."""
    feature_vector = np.asarray(feature_vector).flatten()
    num_features = min(len(feature_vector), len(PROFILE_FEATURE_NAMES))

    contributions = []
    if hasattr(model, "coef_"):
        # Linear model (e.g., Logistic Regression)
        # Contribution = weight * feature_value
        weights = model.coef_[0][:num_features]
        raw_contrib = weights * feature_vector[:num_features]
        for idx in range(num_features):
            val = float(raw_contrib[idx])
            contributions.append({
                "feature": PROFILE_FEATURE_NAMES[idx],
                "value": round(float(feature_vector[idx]), 4),
                "importance": round(abs(val), 4),
                "direction": "Pushes Bot" if val > 0 else "Pushes Human"
            })
    elif hasattr(model, "feature_importances_"):
        # Tree model (e.g., Random Forest)
        importances = model.feature_importances_[:num_features]
        for idx in range(num_features):
            imp = float(importances[idx])
            contributions.append({
                "feature": PROFILE_FEATURE_NAMES[idx],
                "value": round(float(feature_vector[idx]), 4),
                "importance": round(imp, 4),
                "direction": "High Influence" if imp > 0.05 else "Moderate Influence"
            })
    else:
        # Fallback to absolute feature magnitude
        for idx in range(num_features):
            val = float(feature_vector[idx])
            contributions.append({
                "feature": PROFILE_FEATURE_NAMES[idx],
                "value": round(val, 4),
                "importance": round(abs(val), 4),
                "direction": "Feature Value"
            })

    # Sort descending by importance
    contributions.sort(key=lambda x: x["importance"], reverse=True)
    return {
        "method": "Linear / Tree Attribution",
        "top_features": contributions[:top_k],
        "disclaimer": "Feature attributions reflect statistical sensitivity and do not establish causal necessity."
    }


def explain_node_gnn(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: Optional[torch.Tensor],
    target_node_id: int,
    top_k_features: int = 6,
    top_k_edges: int = 5
) -> Dict[str, Any]:
    """Explain a GNN prediction for a target node using Input x Gradient and neighbor edge impact."""
    model.eval()

    # Create a clone of x with gradient tracking
    x_input = x.clone().detach().requires_grad_(True)

    # Forward pass
    is_rgcn = "RGCN" in model.__class__.__name__
    if is_rgcn and edge_type is not None:
        logits = model(x_input, edge_index, edge_type)
    else:
        logits = model(x_input, edge_index)

    probs = F.softmax(logits[target_node_id], dim=-1)
    predicted_class = int(torch.argmax(probs).item())
    confidence = float(probs[predicted_class].item())

    # Gradient of the predicted class score with respect to node features
    target_score = logits[target_node_id, predicted_class]
    target_score.backward(retain_graph=True)

    with torch.no_grad():
        grad = x_input.grad[target_node_id]
        # Input * Gradient attribution
        attributions = (grad * x[target_node_id]).cpu().numpy()

    # Feature attributions for the 20 profile features
    feature_expl = []
    num_prof = min(20, len(attributions))
    for i in range(num_prof):
        attr_val = float(attributions[i])
        feature_expl.append({
            "feature": PROFILE_FEATURE_NAMES[i] if i < len(PROFILE_FEATURE_NAMES) else f"dim_{i}",
            "value": round(float(x[target_node_id, i].item()), 4),
            "attribution": round(abs(attr_val), 4),
            "direction": "Pushes Predicted Class" if attr_val > 0 else "Opposes Predicted Class"
        })
    feature_expl.sort(key=lambda item: item["attribution"], reverse=True)

    # Neighborhood edge attribution: measure logits change when masking 1 neighbor edge at a time
    src, dst = edge_index[0], edge_index[1]
    incident_mask = (src == target_node_id) | (dst == target_node_id)
    incident_edge_indices = torch.where(incident_mask)[0]

    edge_expl = []
    base_prob = confidence

    # Limit to first 15 incident edges for fast, responsive calculation
    num_eval_edges = min(15, len(incident_edge_indices))
    with torch.no_grad():
        for i in range(num_eval_edges):
            e_idx = incident_edge_indices[i].item()
            s, d = src[e_idx].item(), dst[e_idx].item()
            neighbor = d if s == target_node_id else s

            # Mask out this single edge
            keep_mask = torch.ones(edge_index.shape[1], dtype=torch.bool, device=edge_index.device)
            keep_mask[e_idx] = False
            sub_edge_idx = edge_index[:, keep_mask]

            if is_rgcn and edge_type is not None:
                sub_edge_type = edge_type[keep_mask]
                mod_logits = model(x, sub_edge_idx, sub_edge_type)
            else:
                mod_logits = model(x, sub_edge_idx)

            mod_probs = F.softmax(mod_logits[target_node_id], dim=-1)
            mod_prob = float(mod_probs[predicted_class].item())
            diff = abs(base_prob - mod_prob)

            r_type = int(edge_type[e_idx].item()) if edge_type is not None else 0
            edge_expl.append({
                "neighbor_id": neighbor,
                "relation": EDGE_RELATIONS.get(r_type, f"relation_{r_type}"),
                "impact_score": round(diff, 4),
                "influence": "High Structural Influence" if diff > 0.01 else "Moderate"
            })

    edge_expl.sort(key=lambda item: item["impact_score"], reverse=True)

    return {
        "method": "Input-Gradient & Neighborhood Perturbation",
        "predicted_class": "Bot" if predicted_class == 1 else "Human",
        "confidence": round(confidence, 4),
        "top_features": feature_expl[:top_k_features],
        "influential_neighbors": edge_expl[:top_k_edges],
        "disclaimer": "Attributions are local mathematical gradient approximations and do not guarantee ground-truth causal links."
    }

