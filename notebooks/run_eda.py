"""Exploratory Data Analysis script for MGTAB dataset. Generates figures and statistics."""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import torch

from src.data_loader import MGTABDataset, PROFILE_FEATURE_NAMES, EDGE_RELATIONS


def run_eda(raw_dir: str = "data/raw/MGTAB", figures_dir: str = "results/figures"):
    os.makedirs(figures_dir, exist_ok=True)
    print("Loading MGTAB dataset for Exploratory Data Analysis...")
    ds = MGTABDataset(raw_dir)

    features = ds.features.numpy()
    labels = ds.labels_bot.numpy()
    edge_index = ds.edge_index.numpy()
    edge_type = ds.edge_type.numpy()

    # 1. Class Distribution
    num_human = int(np.sum(labels == 0))
    num_bot = int(np.sum(labels == 1))
    total_nodes = len(labels)
    print(f"Class distribution: {num_human} Humans ({num_human/total_nodes*100:.2f}%), {num_bot} Bots ({num_bot/total_nodes*100:.2f}%)")

    plt.figure(figsize=(6, 4))
    bars = plt.bar(["Human (0)", "Bot (1)"], [num_human, num_bot], color=["#1f77b4", "#ff7f0e"], width=0.5, edgecolor="#222")
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 100, f"{b.get_height():,} ({b.get_height()/total_nodes*100:.1f}%)", ha="center", fontweight="bold")
    plt.title("MGTAB Class Distribution (Bot vs Human)")
    plt.ylabel("Number of Accounts")
    plt.ylim(0, num_human * 1.15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "01_class_distribution.png"), dpi=300)
    plt.close()

    # 2. Key Profile Feature Distributions (Bot vs Human)
    # Selected: followers_count (col 6), friends_count (col 7), statuses_count (col 9), verified (col 2)
    plt.figure(figsize=(12, 8))
    feats_to_plot = [
        (6, "followers_count_normalized", "Followers Count (Norm)"),
        (7, "friends_count_normalized", "Friends Count (Norm)"),
        (9, "statuses_count_normalized", "Statuses Count (Norm)"),
        (2, "verified", "Verified Status (Binary)")
    ]

    for i, (col_idx, feat_name, display_name) in enumerate(feats_to_plot, 1):
        plt.subplot(2, 2, i)
        human_vals = features[labels == 0, col_idx]
        bot_vals = features[labels == 1, col_idx]
        
        if col_idx == 2: # binary
            df_bar = pd.DataFrame({
                "Human": [np.mean(human_vals == 0), np.mean(human_vals == 1)],
                "Bot": [np.mean(bot_vals == 0), np.mean(bot_vals == 1)]
            }, index=["Unverified", "Verified"])
            df_bar.plot(kind="bar", ax=plt.gca(), color=["#1f77b4", "#ff7f0e"])
            plt.ylabel("Proportion")
            plt.xticks(rotation=0)
        else:
            sns.kdeplot(human_vals, label="Human", color="#1f77b4", fill=True, alpha=0.3)
            sns.kdeplot(bot_vals, label="Bot", color="#ff7f0e", fill=True, alpha=0.3)
            plt.ylabel("Density")
            plt.legend()
        plt.title(display_name)
        plt.xlabel("Value")
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "02_feature_distributions.png"), dpi=300)
    plt.close()

    # 3. Correlation Heatmap of Profile Features
    df_prof = pd.DataFrame(features[:, :10], columns=PROFILE_FEATURE_NAMES[:10])
    corr = df_prof.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1)
    plt.title("Correlation Matrix of Top 10 Profile Features")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "03_feature_correlation.png"), dpi=300)
    plt.close()

    # 4. Multi-Relational Edge Breakdown
    edge_counts = {}
    for rel_id, rel_name in EDGE_RELATIONS.items():
        count = int(np.sum(edge_type == rel_id))
        edge_counts[rel_name] = count

    plt.figure(figsize=(9, 4.5))
    names = list(edge_counts.keys())
    counts = list(edge_counts.values())
    bars = plt.bar(names, counts, color="#4c6ef5", edgecolor="#212529")
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 5000, f"{b.get_height():,}", ha="center", fontsize=9)
    plt.title("MGTAB Multi-Relational Graph Edge Distribution (1.7M Total Edges)")
    plt.ylabel("Number of Edges")
    plt.xticks(rotation=20)
    plt.ylim(0, max(counts) * 1.15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "04_edge_relations.png"), dpi=300)
    plt.close()

    # 5. Graph Degree Distribution (on default relations: followers + friends)
    rel_mask = (edge_type == 0) | (edge_type == 1)
    active_src = edge_index[0, rel_mask]
    degrees = np.bincount(active_src, minlength=total_nodes)

    plt.figure(figsize=(6, 4))
    plt.hist(degrees, bins=50, color="#2b8a3e", edgecolor="#222", log=True)
    plt.title("Out-Degree Distribution (Followers + Friends, Log Scale)")
    plt.xlabel("Degree (Number of Connections)")
    plt.ylabel("Account Count (Log Scale)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "05_degree_distribution.png"), dpi=300)
    plt.close()

    # 6. Graph Homophily Analysis
    # Homophily h = fraction of edges connecting nodes of the same class
    src_labels = labels[active_src]
    dst_labels = labels[edge_index[1, rel_mask]]
    same_class_edges = np.sum(src_labels == dst_labels)
    total_active_edges = len(src_labels)
    homophily_ratio = same_class_edges / total_active_edges

    human_human = np.sum((src_labels == 0) & (dst_labels == 0))
    bot_bot = np.sum((src_labels == 1) & (dst_labels == 1))
    human_bot = np.sum((src_labels == 0) & (dst_labels == 1))
    bot_human = np.sum((src_labels == 1) & (dst_labels == 0))

    homophily_stats = {
        "total_edges_evaluated": int(total_active_edges),
        "homophily_ratio": round(float(homophily_ratio), 4),
        "human_human_edges": int(human_human),
        "bot_bot_edges": int(bot_bot),
        "cross_class_edges": int(human_bot + bot_human)
    }
    print(f"Graph Homophily Ratio: {homophily_ratio:.4f} ({same_class_edges:,} / {total_active_edges:,} same-class edges)")
    with open(os.path.join(figures_dir, "homophily_stats.json"), "w") as f:
        json.dump(homophily_stats, f, indent=2)

    # 7. Sampled Subgraph Visualization (NetworkX)
    print("Generating sampled subgraph visualization...")
    # Sample a core node with moderate degree and its 1-hop + 2-hop neighborhood up to 50 nodes
    sample_center = 120
    G = nx.Graph()
    
    sub_edges = []
    nodes_included = {sample_center}
    for s, d in zip(active_src, edge_index[1, rel_mask]):
        if s == sample_center or d == sample_center:
            nodes_included.add(int(s))
            nodes_included.add(int(d))
            sub_edges.append((int(s), int(d)))
            if len(nodes_included) >= 45:
                break

    for n in nodes_included:
        G.add_node(n, label=labels[n])
    for s, d in sub_edges:
        G.add_edge(s, d)

    plt.figure(figsize=(8, 7))
    pos = nx.spring_layout(G, seed=42)
    node_colors = ["#ff7f0e" if labels[n] == 1 else "#1f77b4" for n in G.nodes()]
    node_sizes = [250 if n == sample_center else 120 for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9, edgecolors="#111")
    nx.draw_networkx_edges(G, pos, alpha=0.4, edge_color="#666")
    plt.title(f"Sampled Subgraph Around Account #{sample_center}\n(Blue: Human, Orange: Bot)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "06_sampled_subgraph.png"), dpi=300)
    plt.close()

    print("EDA completed successfully! Figures saved to results/figures/.")


if __name__ == "__main__":
    run_eda()

