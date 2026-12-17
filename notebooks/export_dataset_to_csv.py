#!/usr/bin/env python3
"""Exports MGTAB dataset tensors directly into industry-standard CSV files."""

import os
import zipfile
import struct
import csv
import numpy as np

RAW_DIR = "data/raw/MGTAB"
PROCESSED_DIR = "data/processed"
ARTIFACT_DIR = "/Users/akanksha/.gemini/antigravity/brain/4355e221-bf8e-48bc-8849-47d0e8bc0fd6"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

PROFILE_FEATURE_NAMES = [
    "default_profile",
    "default_profile_image",
    "verified",
    "created_at_normalized",
    "geo_enabled",
    "screen_name_length_normalized",
    "followers_count_normalized",
    "friends_count_normalized",
    "protected",
    "statuses_count_normalized",
    "description_length_normalized",
    "has_url",
    "has_location",
    "profile_use_background_image",
    "favourites_count_normalized",
    "contributors_enabled",
    "is_translator",
    "listed_count_normalized",
    "has_extended_profile",
    "followers_friends_ratio_normalized"
]

EDGE_RELATIONS = {
    0: "followers",
    1: "friends",
    2: "mention",
    3: "reply",
    4: "quoted",
    5: "url",
    6: "hashtag"
}

def read_tensor_bytes(pt_path):
    with zipfile.ZipFile(pt_path) as z:
        for name in z.namelist():
            if name.startswith("archive/data/"):
                return z.read(name)
    raise ValueError(f"No tensor data found in {pt_path}")

print("1. Reading binary tensor buffers...")
# 1. Labels
labels_bytes = read_tensor_bytes(os.path.join(RAW_DIR, "labels_bot.pt"))
labels = struct.unpack(f"<{len(labels_bytes)//8}q", labels_bytes)
num_nodes = len(labels)
print(f"Loaded {num_nodes:,} labels.")

# 2. Features (10199 x 788 float32)
feat_bytes = read_tensor_bytes(os.path.join(RAW_DIR, "features.pt"))
# Convert via numpy frombuffer for speed
features_matrix = np.frombuffer(feat_bytes, dtype=np.float32).reshape(num_nodes, 788)
print(f"Loaded features matrix: {features_matrix.shape}")

# 3. Edges
edge_index_bytes = read_tensor_bytes(os.path.join(RAW_DIR, "edge_index.pt"))
edge_index = np.frombuffer(edge_index_bytes, dtype=np.int64).reshape(2, -1)
num_edges = edge_index.shape[1]
print(f"Loaded edge index: {num_edges:,} edges.")

edge_type_bytes = read_tensor_bytes(os.path.join(RAW_DIR, "edge_type.pt"))
edge_type = np.frombuffer(edge_type_bytes, dtype=np.int64)

# Calculate node degrees
in_degrees = np.bincount(edge_index[1], minlength=num_nodes)
out_degrees = np.bincount(edge_index[0], minlength=num_nodes)
total_degrees = in_degrees + out_degrees
print("Calculated network degree statistics.")

# --- Export 1: Primary Accounts Tabular Dataset (.csv) ---
primary_csv_path = os.path.join(PROCESSED_DIR, "fake_profiles_dataset.csv")
artifact_csv_path = os.path.join(ARTIFACT_DIR, "fake_profiles_dataset.csv")

headers = [
    "account_id",
    "label",
    "class_name",
    "network_in_degree",
    "network_out_degree",
    "network_total_degree"
] + PROFILE_FEATURE_NAMES

print(f"Writing primary dataset to: {primary_csv_path} ...")
with open(primary_csv_path, "w", newline="", encoding="utf-8") as f_out, \
     open(artifact_csv_path, "w", newline="", encoding="utf-8") as f_art:
    
    writer1 = csv.writer(f_out)
    writer2 = csv.writer(f_art)
    
    writer1.writerow(headers)
    writer2.writerow(headers)
    
    for i in range(num_nodes):
        row = [
            i,
            int(labels[i]),
            "Bot" if labels[i] == 1 else "Human",
            int(in_degrees[i]),
            int(out_degrees[i]),
            int(total_degrees[i])
        ]
        # Append 20 profile features rounded cleanly
        row.extend([round(float(features_matrix[i, j]), 6) for j in range(20)])
        
        writer1.writerow(row)
        writer2.writerow(row)

print("Primary accounts dataset CSV successfully created!")

# --- Export 2: Social Network Edges (.csv) ---
edges_csv_path = os.path.join(PROCESSED_DIR, "social_network_edges_sample.csv")
artifact_edges_path = os.path.join(ARTIFACT_DIR, "social_network_edges_sample.csv")

# Export first 100,000 edges as a convenient sample CSV (and provide full option)
print("Writing relational edges sample CSV (first 100,000 relations)...")
edge_headers = ["source_account_id", "target_account_id", "relation_id", "relation_name"]

sample_size = min(100000, num_edges)
with open(edges_csv_path, "w", newline="", encoding="utf-8") as f_out, \
     open(artifact_edges_path, "w", newline="", encoding="utf-8") as f_art:
    
    writer1 = csv.writer(f_out)
    writer2 = csv.writer(f_art)
    
    writer1.writerow(edge_headers)
    writer2.writerow(edge_headers)
    
    for e in range(sample_size):
        rel_id = int(edge_type[e])
        rel_name = EDGE_RELATIONS.get(rel_id, "unknown")
        row = [int(edge_index[0, e]), int(edge_index[1, e]), rel_id, rel_name]
        writer1.writerow(row)
        writer2.writerow(row)

print("Edges CSV sample successfully created!")
