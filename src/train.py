"""Training pipelines for classical ML baselines and Graph Neural Networks."""

import os
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from src.models.baselines import BaselineModels
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.models.rgcn import RGCN
from src.preprocessing import FeaturePreprocessor
from src.evaluate import compute_all_metrics
from src.utils import set_seed, get_device


def train_baseline_model(
    model_name: str,
    features: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
    use_profile_only: bool = True,
    random_seed: int = 42,
    save_path: Optional[str] = None
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Train a traditional ML baseline strictly on the training set and evaluate on test."""
    set_seed(random_seed)

    # Preprocessing: StandardScaler fitted ONLY on training split
    preprocessor = FeaturePreprocessor(use_profile_only=use_profile_only)
    scaled_features = preprocessor.fit_transform(features, train_mask)

    X_train = scaled_features[train_mask].numpy()
    y_train = labels[train_mask].numpy()

    X_val = scaled_features[val_mask].numpy()
    y_val = labels[val_mask].numpy()

    X_test = scaled_features[test_mask].numpy()
    y_test = labels[test_mask].numpy()

    model = BaselineModels.get_model(model_name, config, random_state=random_seed)
    model.fit(X_train, y_train)

    # Validation evaluation
    val_preds = model.predict(X_val)
    val_probs = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
    val_metrics = compute_all_metrics(y_val, val_preds, val_probs)

    # Final test evaluation
    test_preds = model.predict(X_test)
    test_probs = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    test_metrics = compute_all_metrics(y_test, test_preds, test_probs)

    if save_path:
        BaselineModels.save_model(model, save_path)
        # Also save preprocessor next to checkpoint
        prep_path = save_path.replace(".joblib", "_preprocessor.joblib")
        preprocessor.save(prep_path)

    return model, test_metrics, {
        "y_true": y_test,
        "y_pred": test_preds,
        "y_prob": test_probs,
        "val_metrics": val_metrics
    }


def train_gnn_model(
    model_name: str,
    data,
    config: Dict[str, Any],
    epochs: int = 100,
    lr: float = 0.005,
    weight_decay: float = 0.0005,
    patience: int = 15,
    device_name: str = "cpu",
    random_seed: int = 42,
    checkpoint_path: Optional[str] = None,
    curve_plot_path: Optional[str] = None
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Any]]:
    """Train a Graph Neural Network with validation early-stopping and checkpointing."""
    set_seed(random_seed)
    device = get_device(device_name)

    # Fit preprocessor strictly on train nodes
    preprocessor = FeaturePreprocessor(use_profile_only=False)
    scaled_x = preprocessor.fit_transform(data.x, data.train_mask).to(device)

    # Move graph to target device
    edge_index = data.edge_index.to(device)
    edge_type = data.edge_type.to(device) if hasattr(data, "edge_type") and data.edge_type is not None else None
    y = data.y.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)
    test_mask = data.test_mask.to(device)

    in_dim = scaled_x.shape[1]
    hidden_dim = config.get("hidden_dim", 128)
    num_layers = config.get("num_layers", 2)
    dropout = config.get("dropout", 0.3)
    out_dim = 2

    # Instantiate model
    model_name_lower = model_name.lower()
    if model_name_lower == "gcn":
        model = GCN(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, num_layers=num_layers, dropout=dropout)
    elif model_name_lower in ["graphsage", "sage"]:
        aggr = config.get("aggr", "mean")
        model = GraphSAGE(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, num_layers=num_layers, dropout=dropout, aggr=aggr)
    elif model_name_lower == "rgcn":
        num_relations = config.get("num_relations", 2)
        model = RGCN(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, num_relations=num_relations, num_layers=num_layers, dropout=dropout)
    else:
        raise ValueError(f"Unknown GNN model: {model_name}")

    model = model.to(device)

    # Handle class imbalance via weighted CrossEntropyLoss
    train_labels = y[train_mask]
    class_counts = torch.bincount(train_labels)
    total_train = train_labels.shape[0]
    # Weight inversely proportional to class frequencies: N / (num_classes * count)
    class_weights = total_train / (2.0 * class_counts.float())
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Training state
    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    temp_best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Forward pass
        if model_name_lower == "rgcn":
            logits = model(scaled_x, edge_index, edge_type)
        else:
            logits = model(scaled_x, edge_index)

        loss_train = criterion(logits[train_mask], y[train_mask])
        loss_train.backward()
        optimizer.step()

        # Evaluation on validation set
        model.eval()
        with torch.no_grad():
            if model_name_lower == "rgcn":
                val_logits = model(scaled_x, edge_index, edge_type)
            else:
                val_logits = model(scaled_x, edge_index)

            val_loss = criterion(val_logits[val_mask], y[val_mask]).item()
            val_probs = torch.softmax(val_logits[val_mask], dim=-1).cpu().numpy()
            val_preds = np.argmax(val_probs, axis=1)
            y_val_np = y[val_mask].cpu().numpy()

            val_f1 = compute_all_metrics(y_val_np, val_preds, val_probs)["macro_f1"]

        history["train_loss"].append(loss_train.item())
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        # Early stopping and checkpointing
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            temp_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Restore best checkpoint
    if temp_best_state is not None:
        model.load_state_dict(temp_best_state)

    # Final test evaluation using the best checkpoint
    model.eval()
    with torch.no_grad():
        if model_name_lower == "rgcn":
            test_logits = model(scaled_x, edge_index, edge_type)
        else:
            test_logits = model(scaled_x, edge_index)

        test_probs = torch.softmax(test_logits[test_mask], dim=-1).cpu().numpy()
        test_preds = np.argmax(test_probs, axis=1)
        y_test_np = y[test_mask].cpu().numpy()

    test_metrics = compute_all_metrics(y_test_np, test_preds, test_probs)
    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_f1"] = round(best_val_f1, 4)

    # Save checkpoint if requested
    if checkpoint_path:
        model.save_checkpoint(checkpoint_path)
        # Also save preprocessor
        prep_path = checkpoint_path.replace(".pt", "_preprocessor.joblib")
        preprocessor.save(prep_path)

    # Plot learning curves if requested
    if curve_plot_path:
        os.makedirs(os.path.dirname(curve_plot_path), exist_ok=True)
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Val Loss")
        plt.axvline(best_epoch - 1, color="red", linestyle="--", label=f"Best Ep ({best_epoch})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"{model_name} Loss Curve")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(history["val_f1"], color="green", label="Val Macro-F1")
        plt.axvline(best_epoch - 1, color="red", linestyle="--", label=f"Best Ep ({best_epoch})")
        plt.xlabel("Epoch")
        plt.ylabel("Macro-F1")
        plt.title(f"{model_name} Validation F1")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(curve_plot_path, dpi=300)
        plt.close()

    return model, test_metrics, {
        "y_true": y_test_np,
        "y_pred": test_preds,
        "y_prob": test_probs,
        "history": history
    }

