"""Evaluation metrics and visualization curves for bot detection models."""

import os
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    roc_curve
)
from src.utils import save_json


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics for binary bot detection (1=bot, 0=human)."""
    acc = float(accuracy_score(y_true, y_pred))
    
    # Bot class metrics (pos_label=1)
    prec_bot = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_bot = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_bot = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    
    # Macro metrics
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    metrics: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision_bot": round(prec_bot, 4),
        "recall_bot": round(rec_bot, 4),
        "f1_bot": round(f1_bot, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp
        }
    }

    # Probability-dependent metrics
    if y_prob is not None:
        # If 2D probability array is passed, use probability of positive class (bot=1)
        prob_positive = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        try:
            roc_auc = float(roc_auc_score(y_true, prob_positive))
            metrics["roc_auc"] = round(roc_auc, 4)
        except Exception:
            metrics["roc_auc"] = None

        try:
            precision_vals, recall_vals, _ = precision_recall_curve(y_true, prob_positive, pos_label=1)
            pr_auc = float(auc(recall_vals, precision_vals))
            metrics["pr_auc"] = round(pr_auc, 4)
        except Exception:
            metrics["pr_auc"] = None
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: str
):
    """Plot and save a styled confusion matrix."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Human (0)", "Bot (1)"],
        yticklabels=["Human (0)", "Bot (1)"]
    )
    plt.title(f"Confusion Matrix: {model_name}")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_roc_pr_curves(
    results_dict: Dict[str, Dict[str, Any]],
    roc_output_path: str,
    pr_output_path: str
):
    """Plot overlaid ROC and Precision-Recall curves for multiple models."""
    os.makedirs(os.path.dirname(roc_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(pr_output_path), exist_ok=True)

    # ROC Curve
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.50)")

    for name, res in results_dict.items():
        if "y_true" in res and "y_prob" in res:
            y_true = res["y_true"]
            prob = res["y_prob"][:, 1] if res["y_prob"].ndim == 2 else res["y_prob"]
            fpr, tpr, _ = roc_curve(y_true, prob)
            roc_auc = roc_auc_score(y_true, prob)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Comparison")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(roc_output_path, dpi=300)
    plt.close()

    # PR Curve
    plt.figure(figsize=(7, 6))
    for name, res in results_dict.items():
        if "y_true" in res and "y_prob" in res:
            y_true = res["y_true"]
            prob = res["y_prob"][:, 1] if res["y_prob"].ndim == 2 else res["y_prob"]
            prec, rec, _ = precision_recall_curve(y_true, prob)
            pr_auc = auc(rec, prec)
            plt.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr_output_path, dpi=300)
    plt.close()

