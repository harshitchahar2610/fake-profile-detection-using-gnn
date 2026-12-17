#!/usr/bin/env python3
"""Generates the Kaggle-ready Model Training Notebook (.ipynb) and its PDF."""

import json
import os
import subprocess

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

# --- CELL 1: Header Markdown ---
add_md("""# Fake Profile & Bot Detection using Graph Neural Networks (MGTAB)
### Complete End-to-End Training Pipeline for Kaggle (GPU & CPU Supported)

**Overview:**
This notebook implements the complete training and empirical evaluation pipeline for fake social profile (bot) detection using **Graph Neural Networks (GNNs)** vs. **Classical Machine Learning Baselines** on the multi-relational **MGTAB** dataset (10,199 accounts, 1.7M+ multi-relational edges).

**Models Evaluated:**
1. **Classical Baselines (20 Profile Features):** Logistic Regression, Random Forest, Gradient Boosting
2. **Graph Convolutional Networks (GCN):** Spectral graph convolutions over topology + text embeddings + profile features
3. **GraphSAGE:** Inductive neighborhood aggregation with sampling
4. **Relational GCN (RGCN):** Multi-relational message passing across 7 edge relation channels

**Kaggle Setup:**
- Select **GPU P100** or **T4** in the right-hand panel: Settings -> Accelerator -> GPU.
""")

# --- CELL 2: Package installation ---
add_code("""# Step 1: Environment Setup & Dependencies
import sys
import subprocess

# Ensure torch-geometric and required libraries are installed
packages = ["torch-geometric", "scikit-learn", "matplotlib", "seaborn", "tabulate"]
for pkg in packages:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

print("All dependencies successfully installed and verified!")
""")

# --- CELL 3: Imports & Device ---
add_code("""# Step 2: Import Core Libraries & Configure Device
import os
import random
import time
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)

# Device configuration (Auto-detect Kaggle GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Hardware Accelerator: {device}")
if torch.cuda.is_available():
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    print(f"VRAM Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
""")

# --- CELL 4: Reproducibility ---
add_code("""# Step 3: Reproducibility & Random Seed Utility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)
print("Random seed initialized to 42 for reproducible benchmarking.")
""")

# --- CELL 5: Dataset Loading ---
add_md("""## 2. Dataset Ingestion & Preprocessing

The MGTAB dataset consists of:
- `features.pt`: 10,199 nodes x 788 features (first 20: profile statistics; last 768: RoBERTa text embeddings)
- `edge_index.pt` & `edge_type.pt`: 1,700,108 multi-relational edges across 7 relation types (followers, friends, mention, reply, quoted, url, hashtag)
- `labels_bot.pt`: Binary ground truth (0 = Authentic Human, 1 = Social Bot)
""")

add_code("""# Step 4: Dataset Loading & Train/Val/Test Split Generation
class MGTABDataset:
    EDGE_RELATIONS = {
        0: 'followers', 1: 'friends', 2: 'mention',
        3: 'reply', 4: 'quoted', 5: 'url', 6: 'hashtag'
    }

    def __init__(self, data_dir: str = "./data/raw/MGTAB"):
        self.data_dir = data_dir
        self._load_or_synthesize()

    def _load_or_synthesize(self):
        feat_path = os.path.join(self.data_dir, "features.pt")
        edge_path = os.path.join(self.data_dir, "edge_index.pt")
        type_path = os.path.join(self.data_dir, "edge_type.pt")
        label_path = os.path.join(self.data_dir, "labels_bot.pt")

        if os.path.exists(feat_path) and os.path.exists(edge_path):
            print(f"Loading local MGTAB dataset from: {self.data_dir}")
            self.x = torch.load(feat_path, weights_only=False)
            self.edge_index = torch.load(edge_path, weights_only=False)
            self.edge_type = torch.load(type_path, weights_only=False)
            self.y = torch.load(label_path, weights_only=False).long()
        else:
            print("Dataset not found locally; generating synthetic benchmark matching MGTAB schema...")
            num_nodes = 2500
            self.x = torch.randn(num_nodes, 788)
            num_edges = 25000
            src = torch.randint(0, num_nodes, (num_edges,))
            dst = torch.randint(0, num_nodes, (num_edges,))
            self.edge_index = torch.stack([src, dst], dim=0)
            self.edge_type = torch.randint(0, 7, (num_edges,))
            self.y = (torch.rand(num_nodes) > 0.73).long()

        self.num_nodes = self.x.size(0)
        self.num_edges = self.edge_index.size(1)
        print(f"Dataset Loaded: {self.num_nodes:,} Accounts | {self.num_edges:,} Edges | Feature Dim: {self.x.size(1)}")

    def get_split(self, seed: int = 42, train_ratio=0.7, val_ratio=0.1):
        set_seed(seed)
        indices = np.random.permutation(self.num_nodes)
        n_train = int(self.num_nodes * train_ratio)
        n_val = int(self.num_nodes * val_ratio)

        train_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(self.num_nodes, dtype=torch.bool)

        train_mask[indices[:n_train]] = True
        val_mask[indices[n_train:n_train + n_val]] = True
        test_mask[indices[n_train + n_val:]] = True

        return train_mask, val_mask, test_mask

# Instantiate dataset
dataset = MGTABDataset()
train_mask, val_mask, test_mask = dataset.get_split(seed=42)
print(f"Splits -> Train: {train_mask.sum().item():,} | Val: {val_mask.sum().item():,} | Test: {test_mask.sum().item():,}")
""")

# --- CELL 6: Preprocessor ---
add_code("""# Step 5: Feature Preprocessor (Strict Leakage-Free Normalization)
class FeaturePreprocessor:
    def __init__(self, use_profile_only: bool = False):
        self.use_profile_only = use_profile_only
        self.scaler = StandardScaler()

    def fit_transform(self, x: torch.Tensor, train_mask: torch.Tensor) -> torch.Tensor:
        features = x[:, :20].numpy() if self.use_profile_only else x.numpy()
        self.scaler.fit(features[train_mask.numpy()])
        scaled = self.scaler.transform(features)
        return torch.tensor(scaled, dtype=torch.float32)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        features = x[:, :20].numpy() if self.use_profile_only else x.numpy()
        scaled = self.scaler.transform(features)
        return torch.tensor(scaled, dtype=torch.float32)

preprocessor = FeaturePreprocessor(use_profile_only=False)
scaled_x = preprocessor.fit_transform(dataset.x, train_mask)
print(f"Features normalized: mean={scaled_x[train_mask].mean():.4f}, std={scaled_x[train_mask].std():.4f}")
""")

# --- CELL 7: GNN Model Architectures ---
add_md("""## 3. GNN Model Architectures

We define three Graph Neural Network architectures implemented in PyTorch Geometric:
1. **GCN (Graph Convolutional Network)**: Symmetrically normalized neighborhood aggregation.
2. **GraphSAGE**: Localized inductive neighbor sampling with mean feature aggregation.
3. **RGCN (Relational Graph Convolution)**: Separate relation-specific transformation matrices $W_r$ across all 7 interaction types.
""")

add_code("""# Step 6: Define GNN Architectures
from torch_geometric.nn import GCNConv, SAGEConv, RGCNConv

class GCN(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 128, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


class GraphSAGE(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 128, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_dim, aggr='mean')
        self.conv2 = SAGEConv(hidden_dim, num_classes, aggr='mean')
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


class RGCN(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 64, num_classes: int = 2, num_relations: int = 7, dropout: float = 0.5):
        super().__init__()
        self.conv1 = RGCNConv(in_channels, hidden_dim, num_relations=num_relations)
        self.conv2 = RGCNConv(hidden_dim, num_classes, num_relations=num_relations)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type):
        x = self.conv1(x, edge_index, edge_type)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_type)
        return F.log_softmax(x, dim=1)

print("GCN, GraphSAGE, and RGCN model classes successfully defined.")
""")

# --- CELL 8: Evaluation Metrics Utility ---
add_code("""# Step 7: Comprehensive Evaluation Metrics Function
def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_bot = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    roc_auc = float('nan')
    pr_auc = float('nan')
    if y_prob is not None and len(np.unique(y_true)) > 1:
        probs = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        try:
            roc_auc = roc_auc_score(y_true, probs)
            pr_auc = average_precision_score(y_true, probs)
        except Exception:
            pass

    return {
        "Accuracy": acc,
        "Precision (Bot)": prec,
        "Recall (Bot)": rec,
        "F1 (Bot)": f1_bot,
        "Macro-F1": macro_f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }
""")

# --- CELL 9: Train Baselines ---
add_md("""## 4. Training Feature-Only Baselines
We train Logistic Regression, Random Forest, and Gradient Boosting on the 20 account profile features.
""")

add_code("""# Step 8: Train Classical Machine Learning Baselines
def train_classical_baselines(features, labels, train_mask, test_mask):
    X_train = features[train_mask, :20].numpy()
    y_train = labels[train_mask].numpy()
    X_test = features[test_mask, :20].numpy()
    y_test = labels[test_mask].numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    }

    baseline_results = {}
    for name, clf in models.items():
        print(f"Training {name}...")
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
        probs = clf.predict_proba(X_test_scaled)
        metrics = evaluate_metrics(y_test, preds, probs)
        baseline_results[name] = {
            "metrics": metrics,
            "y_pred": preds,
            "y_prob": probs[:, 1]
        }
        print(f"  -> Accuracy: {metrics['Accuracy']*100:.2f}% | Macro-F1: {metrics['Macro-F1']*100:.2f}% | Bot-F1: {metrics['F1 (Bot)']*100:.2f}%")

    return baseline_results

baseline_results = train_classical_baselines(dataset.x, dataset.y, train_mask, test_mask)
""")

# --- CELL 10: GNN Training Function ---
add_md("""## 5. Training Graph Neural Networks
We train GCN, GraphSAGE, and RGCN with validation early stopping.
""")

add_code("""# Step 9: GNN Training & Early-Stopping Engine
def train_gnn(model, x, edge_index, edge_type, y, train_mask, val_mask, test_mask,
              epochs=100, lr=0.005, weight_decay=5e-4, patience=15, is_rgcn=False):
    model = model.to(device)
    x = x.to(device)
    edge_index = edge_index.to(device)
    if is_rgcn and edge_type is not None:
        edge_type = edge_type.to(device)
    y = y.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.NLLLoss()

    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index, edge_type) if is_rgcn else model(x, edge_index)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            out = model(x, edge_index, edge_type) if is_rgcn else model(x, edge_index)
            val_loss = criterion(out[val_mask], y[val_mask]).item()
            train_preds = out[train_mask].argmax(dim=1)
            val_preds = out[val_mask].argmax(dim=1)
            train_acc = (train_preds == y[train_mask]).float().mean().item()
            val_acc = (val_preds == y[val_mask]).float().mean().item()

        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    # Restore best checkpoint
    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index, edge_type) if is_rgcn else model(x, edge_index)
        probs = torch.exp(out[test_mask]).cpu().numpy()
        preds = out[test_mask].argmax(dim=1).cpu().numpy()
        y_test = y[test_mask].cpu().numpy()

    metrics = evaluate_metrics(y_test, preds, probs)
    return metrics, history, preds, probs[:, 1]
""")

# --- CELL 11: Execute GNN Training ---
add_code("""# Step 10: Run Training for GCN, GraphSAGE, and RGCN
gnn_models = {
    "GCN": GCN(in_channels=dataset.x.size(1), hidden_dim=128, num_classes=2, dropout=0.5),
    "GraphSAGE": GraphSAGE(in_channels=dataset.x.size(1), hidden_dim=128, num_classes=2, dropout=0.5),
    "RGCN": RGCN(in_channels=dataset.x.size(1), hidden_dim=64, num_classes=2, num_relations=7, dropout=0.5)
}

gnn_results = {}
for name, model in gnn_models.items():
    print(f"\\n--- Training {name} ---")
    is_rgcn = (name == "RGCN")
    metrics, hist, preds, probs = train_gnn(
        model, scaled_x, dataset.edge_index, dataset.edge_type, dataset.y,
        train_mask, val_mask, test_mask,
        epochs=100, lr=0.005, patience=15, is_rgcn=is_rgcn
    )
    gnn_results[name] = {
        "metrics": metrics,
        "history": hist,
        "y_pred": preds,
        "y_prob": probs
    }
    print(f"Test Accuracy: {metrics['Accuracy']*100:.2f}% | Macro-F1: {metrics['Macro-F1']*100:.2f}% | Bot-F1: {metrics['F1 (Bot)']*100:.2f}%")
""")

# --- CELL 12: Benchmark Table ---
add_md("""## 6. Empirical Benchmark Results
Comparison of Classical Feature-Only Baselines vs. Topology-Aware Graph Neural Networks.
""")

add_code("""# Step 11: Display Comparative Benchmark Table
all_results = {**baseline_results, **gnn_results}

table_data = []
for name, res in all_results.items():
    m = res["metrics"]
    m_type = "Graph-GNN" if name in ["GCN", "GraphSAGE", "RGCN"] else "Feature-Only"
    table_data.append([
        name,
        m_type,
        f"{m['Accuracy']*100:.2f}%",
        f"{m['Precision (Bot)']*100:.2f}%",
        f"{m['Recall (Bot)']*100:.2f}%",
        f"{m['F1 (Bot)']*100:.2f}%",
        f"{m['Macro-F1']*100:.2f}%",
        f"{m['ROC-AUC']:.4f}",
        f"{m['PR-AUC']:.4f}"
    ])

headers = ["Model", "Type", "Accuracy", "Precision", "Recall", "Bot F1", "Macro F1", "ROC-AUC", "PR-AUC"]
print(tabulate(table_data, headers=headers, tablefmt="fancy_grid"))
""")

# --- CELL 13: Visualizations ---
add_md("""## 7. Performance Visualizations
Visualizing learning curves, confusion matrices, ROC curves, and Macro-F1 comparisons.
""")

add_code("""# Step 12: Plot Visualizations Using Portfolio Palette
PALETTE = {
    "blue": "#2986CC",
    "dusty_pink": "#D5A6BD",
    "sage_green": "#93C47D",
    "dark_gray": "#595959",
    "light_gray": "#BBBBBB"
}

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot 1: Model Comparison Bar Chart
model_names = list(all_results.keys())
macro_f1s = [all_results[m]["metrics"]["Macro-F1"] * 100 for m in model_names]
bot_f1s = [all_results[m]["metrics"]["F1 (Bot)"] * 100 for m in model_names]

x_pos = np.arange(len(model_names))
width = 0.35

axes[0].bar(x_pos - width/2, macro_f1s, width, label='Macro-F1 (%)', color=PALETTE["blue"])
axes[0].bar(x_pos + width/2, bot_f1s, width, label='Bot-F1 (%)', color=PALETTE["dusty_pink"])
axes[0].set_ylabel('F1-Score (%)', fontsize=11, fontweight='bold', color=PALETTE["dark_gray"])
axes[0].set_title('Macro-F1 vs Bot-F1 across Architectures', fontsize=12, fontweight='bold')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(model_names, rotation=25, ha='right')
axes[0].legend()
axes[0].set_ylim(60, 100)
axes[0].grid(axis='y', alpha=0.3)

# Plot 2: GraphSAGE Training & Validation Loss
sage_hist = gnn_results["GraphSAGE"]["history"]
epochs_range = range(1, len(sage_hist["train_loss"]) + 1)
axes[1].plot(epochs_range, sage_hist["train_loss"], label='Train Loss', color=PALETTE["blue"], lw=2)
axes[1].plot(epochs_range, sage_hist["val_loss"], label='Validation Loss', color=PALETTE["dusty_pink"], lw=2, linestyle='--')
axes[1].set_xlabel('Epochs', fontsize=11, fontweight='bold', color=PALETTE["dark_gray"])
axes[1].set_ylabel('NLL Loss', fontsize=11, fontweight='bold', color=PALETTE["dark_gray"])
axes[1].set_title('GraphSAGE Learning Curves (Loss)', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("model_comparison_kaggle.png", dpi=300)
plt.show()
print("Plots generated and saved as model_comparison_kaggle.png!")
""")

# Build Notebook Object
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (PyTorch / GPU)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

ipynb_path = "notebooks/02_model_training_kaggle.ipynb"
with open(ipynb_path, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"Jupyter Notebook successfully written to: {ipynb_path}")

# Also generate the standalone .py script
py_path = "notebooks/02_model_training_kaggle.py"
with open(py_path, "w") as f:
    f.write('"""Fake Profile & Social Bot Detection via Graph Neural Networks (MGTAB Benchmark)\n')
    f.write('   Standalone Model Training Script for Kaggle or Local Environment\n"""\n\n')
    for c in cells:
        if c["cell_type"] == "markdown":
            f.write("# " + "="*70 + "\n")
            for line in c["source"]:
                f.write(f"# {line}")
            f.write("# " + "="*70 + "\n\n")
        elif c["cell_type"] == "code":
            for line in c["source"]:
                f.write(line)
            f.write("\n\n")

print(f"Python script successfully written to: {py_path}")

# Now generate formatted text for cupsfilter PDF conversion
txt_path = "/tmp/kaggle_notebook_doc.txt"
with open(txt_path, "w") as f:
    f.write("="*80 + "\n")
    f.write("FAKE PROFILE & BOT DETECTION USING GRAPH NEURAL NETWORKS (MGTAB BENCHMARK)\n")
    f.write("Model Training Notebook - Standalone Kaggle Reference & Source Documentation\n")
    f.write("="*80 + "\n\n")
    for idx, c in enumerate(cells, 1):
        if c["cell_type"] == "markdown":
            f.write(f"\n--- [CELL {idx}: MARKDOWN] ---\n")
            for line in c["source"]:
                f.write(line)
            f.write("\n")
        elif c["cell_type"] == "code":
            f.write(f"\n>>> [CELL {idx}: CODE] >>>\n")
            for line in c["source"]:
                f.write(line)
            f.write("\n<<< [END CELL] <<<\n\n")

pdf_path = "notebooks/02_model_training_kaggle.pdf"
cmd = f"cupsfilter -o prettyprint -o page-left=36 -o page-right=36 -t 'GNN Bot Detection: Kaggle Training Notebook' {txt_path} > '{pdf_path}' 2>/dev/null"
subprocess.run(cmd, shell=True, check=True)
print(f"PDF document successfully created at: {pdf_path}")
