"""Experiment runner: trains baselines and GNNs across multiple seeds and compiles results."""

import os
import argparse
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_config, set_seed, save_json
from src.data_loader import MGTABDataset
from src.models.baselines import BaselineModels
from src.train import train_baseline_model, train_gnn_model
from src.evaluate import (
    plot_confusion_matrix,
    plot_roc_pr_curves
)


def run_all_experiments(config_path: str = "config.yaml"):
    """Execute complete training and evaluation pipeline across seeds."""
    cfg = load_config(config_path)

    # Prepare directories
    os.makedirs(cfg["paths"]["checkpoints_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["preprocessing_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["metrics_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["figures_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["logs_dir"], exist_ok=True)

    print("=" * 70)
    print("STARTING FAKE PROFILE GNN BENCHMARK EXPERIMENTS")
    print("=" * 70)

    # 1. Load MGTAB dataset
    dataset_name = cfg["dataset"]["name"]
    raw_dir = cfg["dataset"]["raw_dir"]
    print(f"\n[1/5] Loading real dataset: {dataset_name} from '{raw_dir}'...")
    ds = MGTABDataset(raw_dir)
    print(f"-> Total accounts (nodes): {ds.num_nodes}")
    print(f"-> Total features per node: {ds.feature_dim} (20 profile + 768 text)")
    print(f"-> Total graph relations: {len(np.unique(ds.edge_type.numpy()))}")
    
    seeds = cfg["training"]["random_seeds"]
    print(f"-> Running experiment suite across {len(seeds)} random seeds: {seeds}")

    # Track results per model across seeds
    all_seed_results: Dict[str, List[Dict[str, Any]]] = {}
    best_models_artifacts: Dict[str, Dict[str, Any]] = {}

    model_list = [
        ("Logistic_Regression", "baseline", "logistic_regression"),
        ("Random_Forest", "baseline", "random_forest"),
        ("Gradient_Boosting", "baseline", "gradient_boosting"),
        ("GCN", "gnn", "gcn"),
        ("GraphSAGE", "gnn", "graphsage"),
        ("RGCN", "gnn", "rgcn")
    ]

    for model_name, model_type, config_key in model_list:
        print("\n" + "-" * 60)
        print(f"Evaluating Model: {model_name} (Type: {model_type})")
        print("-" * 60)
        all_seed_results[model_name] = []
        best_f1 = -1.0
        best_artifact = None

        for seed_idx, seed in enumerate(seeds):
            print(f"--> [Seed {seed} ({seed_idx + 1}/{len(seeds)})]")
            
            # Prepare data with stratified split using current seed
            selected_relations = cfg["dataset"]["selected_relations"]
            pyg_data = ds.get_pyg_data(
                task=cfg["dataset"]["task"],
                selected_relations=selected_relations,
                seed=seed,
                train_ratio=cfg["dataset"]["splits"]["train_ratio"],
                val_ratio=cfg["dataset"]["splits"]["val_ratio"],
                test_ratio=cfg["dataset"]["splits"]["test_ratio"]
            )

            ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], f"{model_name.lower()}_seed{seed}.{'pt' if model_type == 'gnn' else 'joblib'}")

            if model_type == "baseline":
                m_config = cfg["models"].get(config_key, {})
                model, test_metrics, run_data = train_baseline_model(
                    model_name=config_key,
                    features=pyg_data.x,
                    labels=pyg_data.y,
                    train_mask=pyg_data.train_mask,
                    val_mask=pyg_data.val_mask,
                    test_mask=pyg_data.test_mask,
                    config=m_config,
                    use_profile_only=True,
                    random_seed=seed,
                    save_path=ckpt_path
                )
            else:
                gnn_config = cfg["models"].get(config_key, {})
                curve_path = os.path.join(cfg["paths"]["figures_dir"], f"curve_{model_name.lower()}_seed{seed}.png")
                model, test_metrics, run_data = train_gnn_model(
                    model_name=config_key,
                    data=pyg_data,
                    config=gnn_config,
                    epochs=cfg["training"]["epochs"],
                    lr=cfg["training"]["lr"],
                    weight_decay=cfg["training"]["weight_decay"],
                    patience=cfg["training"]["early_stopping_patience"],
                    device_name=cfg["training"]["device"],
                    random_seed=seed,
                    checkpoint_path=ckpt_path,
                    curve_plot_path=curve_path
                )

            all_seed_results[model_name].append(test_metrics)
            print(f"    Test Accuracy: {test_metrics['accuracy']:.4f} | Bot F1: {test_metrics['f1_bot']:.4f} | Macro F1: {test_metrics['macro_f1']:.4f} | ROC-AUC: {test_metrics.get('roc_auc')}")

            # Keep track of the best seed run for final saving & curve plots
            if test_metrics["macro_f1"] > best_f1:
                best_f1 = test_metrics["macro_f1"]
                best_artifact = {
                    "model": model,
                    "metrics": test_metrics,
                    "run_data": run_data,
                    "seed": seed,
                    "checkpoint_path": ckpt_path
                }

        # Save best model as the canonical checkpoint for API inference
        canonical_ckpt = os.path.join(cfg["paths"]["checkpoints_dir"], f"{model_name.lower()}_best.{'pt' if model_type == 'gnn' else 'joblib'}")
        if model_type == "baseline":
            BaselineModels.save_model(best_artifact["model"], canonical_ckpt)
        else:
            best_artifact["model"].save_checkpoint(canonical_ckpt)

        # Copy matching fitted preprocessor
        orig_prep = best_artifact["checkpoint_path"].replace(".pt", "_preprocessor.joblib")
        if not orig_prep.endswith("_preprocessor.joblib"):
            orig_prep = best_artifact["checkpoint_path"].replace(".joblib", "_preprocessor.joblib")
        canon_prep = canonical_ckpt.replace(".pt", "_preprocessor.joblib")
        if not canon_prep.endswith("_preprocessor.joblib"):
            canon_prep = canonical_ckpt.replace(".joblib", "_preprocessor.joblib")
        if os.path.exists(orig_prep):
            import shutil
            shutil.copy(orig_prep, canon_prep)

        # Plot confusion matrix for best run
        cm_path = os.path.join(cfg["paths"]["figures_dir"], f"confusion_matrix_{model_name.lower()}.png")
        plot_confusion_matrix(
            best_artifact["run_data"]["y_true"],
            best_artifact["run_data"]["y_pred"],
            model_name=model_name,
            output_path=cm_path
        )

        best_models_artifacts[model_name] = best_artifact

    # 3. Aggregate metrics across seeds (mean ± std)
    print("\n" + "=" * 70)
    print("COMPUTING FINAL SUMMARY TABLE ACROSS RANDOM SEEDS")
    print("=" * 70)

    summary_rows = []
    for model_name, seed_metrics in all_seed_results.items():
        accs = [m["accuracy"] for m in seed_metrics]
        prec_bots = [m["precision_bot"] for m in seed_metrics]
        rec_bots = [m["recall_bot"] for m in seed_metrics]
        f1_bots = [m["f1_bot"] for m in seed_metrics]
        macro_f1s = [m["macro_f1"] for m in seed_metrics]
        roc_aucs = [m["roc_auc"] for m in seed_metrics if m.get("roc_auc") is not None]
        pr_aucs = [m["pr_auc"] for m in seed_metrics if m.get("pr_auc") is not None]

        row = {
            "Model": model_name,
            "Type": "Feature-Only" if model_name in ["Logistic_Regression", "Random_Forest", "Gradient_Boosting"] else "Graph-GNN",
            "Accuracy": f"{np.mean(accs):.4f} ± {np.std(accs):.4f}",
            "Precision (Bot)": f"{np.mean(prec_bots):.4f} ± {np.std(prec_bots):.4f}",
            "Recall (Bot)": f"{np.mean(rec_bots):.4f} ± {np.std(rec_bots):.4f}",
            "F1-Score (Bot)": f"{np.mean(f1_bots):.4f} ± {np.std(f1_bots):.4f}",
            "Macro-F1": f"{np.mean(macro_f1s):.4f} ± {np.std(macro_f1s):.4f}",
            "ROC-AUC": f"{np.mean(roc_aucs):.4f} ± {np.std(roc_aucs):.4f}" if len(roc_aucs) > 0 else "N/A",
            "PR-AUC": f"{np.mean(pr_aucs):.4f} ± {np.std(pr_aucs):.4f}" if len(pr_aucs) > 0 else "N/A",
            "raw_macro_f1_mean": float(np.mean(macro_f1s)),
            "raw_macro_f1_std": float(np.std(macro_f1s)),
            "raw_accuracy_mean": float(np.mean(accs)),
            "raw_accuracy_std": float(np.std(accs)),
            "raw_f1_bot_mean": float(np.mean(f1_bots)),
            "raw_f1_bot_std": float(np.std(f1_bots))
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    print("\nBenchmark Summary Table:")
    print(df_summary[["Model", "Type", "Accuracy", "F1-Score (Bot)", "Macro-F1", "ROC-AUC", "PR-AUC"]].to_string(index=False))

    # Save to CSV and JSON
    csv_path = os.path.join(cfg["paths"]["metrics_dir"], "model_comparison.csv")
    json_path = os.path.join(cfg["paths"]["metrics_dir"], "model_comparison.json")
    seed_json_path = os.path.join(cfg["paths"]["metrics_dir"], "seed_results.json")

    df_summary.to_csv(csv_path, index=False)
    save_json(summary_rows, json_path)
    save_json(all_seed_results, seed_json_path)

    # 4. Generate Comparative Plots
    # A) Model Comparison Bar Chart
    plt.figure(figsize=(10, 5))
    models_plot = [r["Model"] for r in summary_rows]
    f1_means = [r["raw_macro_f1_mean"] for r in summary_rows]
    f1_stds = [r["raw_macro_f1_std"] for r in summary_rows]
    colors = ["#4C6EF5" if r["Type"] == "Graph-GNN" else "#868E96" for r in summary_rows]

    plt.bar(models_plot, f1_means, yerr=f1_stds, capsize=5, color=colors, alpha=0.85, edgecolor="#212529")
    plt.ylabel("Macro-F1 Score")
    plt.title("Model Comparison: Feature-Only Baselines vs Graph Neural Networks")
    plt.ylim(0.5, 1.0)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=20)
    plt.tight_layout()
    bar_plot_path = os.path.join(cfg["paths"]["figures_dir"], "model_comparison_bar.png")
    plt.savefig(bar_plot_path, dpi=300)
    plt.close()

    # B) Comparative ROC and PR Curves for best models
    curve_data = {
        m: best_models_artifacts[m]["run_data"]
        for m in best_models_artifacts
    }
    roc_plot_path = os.path.join(cfg["paths"]["figures_dir"], "roc_curves.png")
    pr_plot_path = os.path.join(cfg["paths"]["figures_dir"], "pr_curves.png")
    plot_roc_pr_curves(curve_data, roc_plot_path, pr_plot_path)

    print("\n[5/5] All experiments finished!")
    print(f"-> Saved metrics table to: {csv_path}")
    print(f"-> Saved figures to: {cfg['paths']['figures_dir']}/")
    print(f"-> Saved best model checkpoints to: {cfg['paths']['checkpoints_dir']}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run_all_experiments(args.config)
