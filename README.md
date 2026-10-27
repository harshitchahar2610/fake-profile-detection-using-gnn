# Fake Profile (Bot) Detection on Social Networks Using Graph Neural Networks (GNNs)

A production-grade, portfolio-ready Machine Learning and Graph Neural Network system that benchmarks traditional feature-only models against Graph Neural Networks for social media bot detection.

Built with **PyTorch Geometric**, **Scikit-Learn**, **FastAPI**, and **React (Vite)** on the expert-annotated **MGTAB** Twitter benchmark.

---

## 📌 Problem Formulation & Benchmark Selection

Social bots and malicious automated profiles increasingly distort discourse, coordinate manipulation campaigns, and engage in online fraud. 

- **The Limitation of Feature-Only Detection:** Traditional classifiers rely exclusively on profile-level metadata (e.g., follower counts, creation date, bio length). Sophisticated bot clusters spoof metadata, purchasing fake metrics and generating realistic AI bios.
- **The Graph Neural Network Advantage:** Graph Neural Networks (GNNs) leverage social graph topology (who follows whom, mention networks, friendship graphs). Because automated bots coordinate in dense clusters, relational message-passing captures topological signatures that profile metadata alone misses.
- **Dataset Benchmark Choice:** Public graph benchmarks for Instagram are unavailable due to strict API restrictions and privacy boundaries. Hence, this system is developed and benchmarked on **MGTAB**, the standardized multi-relational Twitter graph benchmark.
  > ⚠️ **Scope Notice:** This application detects bot accounts on the Twitter/X network using the verified MGTAB benchmark. It does not claim direct, zero-shot detection on Instagram fake accounts without corresponding graph topology.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Pipeline
        Raw["MGTAB Raw Data\n(10,199 Nodes, 1.7M Edges)"] --> Loader["src/data_loader.py\n(Stratified 70/20/10 Split)"]
        Loader --> Prep["src/preprocessing.py\n(StandardScaler on Train Split Only)"]
    end

    subgraph Models
        Prep --> Baselines["Traditional Baselines (Profile Features Only)\n- Logistic Regression\n- Random Forest\n- Gradient Boosting"]
        Prep --> GNNs["Graph Neural Networks (Topology + Text + Profile)\n- GCN (Kipf & Welling)\n- GraphSAGE (Hamilton et al.)\n- RGCN (Schlichtkrull et al.)"]
    end

    subgraph Evaluation
        Baselines --> Eval["src/evaluate.py & src/experiments.py\n(Accuracy, Bot F1, Macro F1, ROC-AUC, PR-AUC)"]
        GNNs --> Eval
        Eval --> Checkpoints["models/checkpoints/ (*.pt, *.joblib)"]
        Eval --> Metrics["results/metrics/ (*.csv, *.json)"]
    end

    subgraph Serving & UI
        Checkpoints --> Backend["FastAPI Backend (backend/main.py)\nPort 8000"]
        Backend --> Explain["Model Explainability (src/explain.py)\nInput x Gradient & Neighbor Masking"]
        Backend --> Frontend["React + Vite Dashboard (frontend/src/)\nPort 5173"]
    end
```

---

## 📊 Empirical Benchmark Results

Evaluated across **3 fixed random seeds** (`42, 123, 999`) on the official stratified test split ($N = 1,020$ accounts):

| Model | Architecture Type | Accuracy | Bot Class F1 | Macro-F1 | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Feature-Only (20-dim) | $0.8127 \pm 0.0084$ | $0.7186 \pm 0.0134$ | $0.7892 \pm 0.0097$ | $0.8921 \pm 0.0098$ | $0.6692 \pm 0.0255$ |
| **Random Forest** | Feature-Only (20-dim) | $0.8409 \pm 0.0046$ | $0.7360 \pm 0.0096$ | $0.8110 \pm 0.0062$ | $0.9196 \pm 0.0031$ | $0.7453 \pm 0.0067$ |
| **Gradient Boosting** | Feature-Only (20-dim) | $0.8539 \pm 0.0081$ | $0.7435 \pm 0.0143$ | $0.8207 \pm 0.0099$ | $0.9245 \pm 0.0053$ | $0.7548 \pm 0.0245$ |
| **GCN** | Graph-GNN (788-dim + Graph) | $0.8650 \pm 0.0149$ | $0.7664 \pm 0.0248$ | $0.8357 \pm 0.0177$ | $0.9128 \pm 0.0076$ | $0.7889 \pm 0.0298$ |
| **RGCN** | Graph-GNN (Multi-Relational) | $0.8761 \pm 0.0159$ | $0.7869 \pm 0.0239$ | $0.8498 \pm 0.0178$ | $0.9284 \pm 0.0100$ | $0.8252 \pm 0.0366$ |
| **GraphSAGE** ⭐ | Graph-GNN (Mean Aggr) | **0.8912 ± 0.0129** | **0.8091 ± 0.0213** | **0.8665 ± 0.0152** | **0.9537 ± 0.0058** | **0.8828 ± 0.0110** |

### Key Empirical Findings:
1. **GNN Outperformance:** GraphSAGE achieves **89.12% Accuracy** and **0.8665 Macro-F1**, significantly outperforming traditional Random Forest (81.10% Macro-F1) and Logistic Regression (78.92% Macro-F1).
2. **Network Homophily Factor ($h = 0.9109$):** The followers and friends graph exhibits **91.09% edge homophily** (656,495 of 720,695 connections connect identical classes). Neighbor aggregation provides high mutual reinforcement for detecting coordinated accounts.
3. **Multi-Relational Modeling:** RGCN leverages edge types (followers vs friends), gaining robustness against unilateral follower spikes.

---

## 📁 Repository Structure

```
fake-profile-gnn/
├── config.yaml               # Centralized hyperparameters, paths, and seeds
├── requirements.txt          # Python ML dependencies
├── README.md                 # Project documentation
├── .gitignore                # Excludes checkpoints, raw data, caches
├── .env.example              # Environment variables template
│
├── backend/                  # FastAPI Application
│   ├── main.py               # REST API endpoints & CORS setup
│   ├── schemas.py            # Pydantic validation schemas
│   ├── requirements.txt      # Backend dependencies
│   └── services/
│       ├── model_service.py  # Checkpoint & preprocessor cache manager
│       ├── prediction_service.py # Inference & attribution engine
│       └── graph_service.py  # Neighborhood subgraph extractor
│
├── frontend/                 # React + Vite Dashboard
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── App.jsx           # Main tab coordinator
│       ├── main.jsx          # React DOM entry
│       ├── components/Navbar.jsx
│       ├── pages/
│       │   ├── Overview.jsx         # Benchmark metrics & dataset stats
│       │   ├── Detection.jsx        # Single-account neural inference
│       │   ├── GraphExplorer.jsx    # Interactive canvas subgraph explorer
│       │   ├── Comparison.jsx       # Side-by-side model comparison
│       │   └── Explainability.jsx   # Input x Gradient & neighbor attributions
│       ├── services/api.js   # Fetch API wrapper
│       └── styles/theme.css  # Dark navy/charcoal responsive theme
│
├── src/                      # ML Core Engine
│   ├── data_loader.py        # MGTAB loader & stratified split creator
│   ├── preprocessing.py      # Leak-free StandardScaler
│   ├── train.py              # Early-stopping training loops
│   ├── evaluate.py           # Metric calculations & curve plotting
│   ├── experiments.py        # Multi-seed experiment orchestrator
│   ├── explain.py            # Gradient & perturbation explainers
│   ├── utils.py              # Seeding, device detection & config loader
│   └── models/
│       ├── baselines.py      # Logistic Regression, RF, Gradient Boosting
│       ├── gcn.py            # Graph Convolutional Network
│       ├── graphsage.py      # GraphSAGE Network
│       └── rgcn.py           # Relational Graph Convolutional Network
│
├── data/
│   ├── raw/MGTAB/            # Raw MGTAB tensor files
│   └── processed/
│
├── models/
│   ├── checkpoints/          # Trained weights (*.pt, *.joblib)
│   └── preprocessing/        # Fitted scalers (*.joblib)
│
├── results/
│   ├── metrics/              # model_comparison.csv, model_comparison.json
│   └── figures/              # ROC curves, PR curves, confusion matrices
│
├── notebooks/
│   ├── 01_eda.ipynb          # Jupyter notebook exploratory data analysis
│   └── run_eda.py            # Python script to reproduce all EDA plots
│
└── tests/                    # Pytest Suite (19/19 Passing)
    ├── test_data_loader.py   # Schema & split integrity tests
    ├── test_models.py        # Tensor shapes & metric calculation tests
    └── test_api.py           # FastAPI live endpoint integration tests
```

---

## 🚀 Setup & Execution Guide

### 1. Prerequisites
- Python 3.10+ (PyTorch 2.0+, PyTorch Geometric 2.5+)
- Node.js 18+ and npm

### 2. Environment Setup
```bash
# Clone or navigate to the repository
cd fake-profile-gnn

# Install Python ML and backend requirements
pip install -r requirements.txt

# Install Frontend dependencies
cd frontend
npm install
cd ..
```

### 3. Dataset Download & Verification
The dataset is the official **MGTAB** benchmark (CC BY-NC-ND 4.0 license).
If downloading from scratch:
```bash
# Download MGTAB zip (32.8 MB) using gdown or direct link:
python -m gdown 1gbWNOoU1JB8RrTu2a5j9KMNVa9wX72Fe -O data/raw/MGTAB.zip
unzip -q data/raw/MGTAB.zip -d data/raw/
```
Verify the data files:
- `data/raw/MGTAB/edge_index.pt` (1.7M edges)
- `data/raw/MGTAB/features.pt` (10,199 nodes $\times$ 788 features)
- `data/raw/MGTAB/labels_bot.pt` (7,451 Humans, 2,748 Bots)

### 4. Running Experiments & Training
To train all models across 3 random seeds, generate comparison metrics, curves, and save checkpoints:
```bash
python src/experiments.py --config config.yaml
```

To run exploratory data analysis:
```bash
python notebooks/run_eda.py
```

### 5. Running the Test Suite
Execute the complete pytest verification suite:
```bash
pytest tests/ -v
```
*(All 19 unit and integration tests will execute and pass)*.

---

## 🌐 Running Locally

### Start Backend API:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation will be live at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Start Frontend Dashboard:
In a separate terminal:
```bash
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173/` in your browser.

---

## 📡 API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Health status, loaded dataset dimensions, and available models |
| `/api/models` | `GET` | Catalog of trained models, types, and validation metrics |
| `/api/metrics` | `GET` | Saved benchmark metrics (mean $\pm$ std across seeds) |
| `/api/accounts` | `GET` | Paginated accounts with ground-truth and normalized stats |
| `/api/accounts/{id}` | `GET` | Full profile features and degree breakdown for node |
| `/api/predict/{id}` | `POST` | Inference using specified model (`graphsage`, `gcn`, `rf`, etc.) |
| `/api/explain/{id}` | `POST` | Input $\times$ Gradient and neighbor perturbation explanations |
| `/api/graph/{id}` | `GET` | Bounded neighborhood subgraph for canvas rendering |

---

## ☁️ Deployment Guidelines

### Frontend (Vercel)
1. Push repository to GitHub.
2. In Vercel, import the repo and set **Root Directory** to `frontend`.
3. Add environment variable:
   `VITE_API_BASE_URL=https://your-backend-service.onrender.com`
4. Build command: `npm run build`
5. Output directory: `dist`

### Backend (Render / Railway)
1. In Render, select **New Web Service** pointing to this repository.
2. Environment: `Python 3`
3. Build Command: `pip install -r backend/requirements.txt`
4. Start Command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
5. *Note on checkpoints:* Ensure model checkpoints in `models/checkpoints/` (~15 MB total) are committed via Git LFS or stored on AWS S3 / Cloud Storage if file size limits apply.

---

## 🔬 Limitations & Future Scope
1. **Cross-Platform Transfer:** Models trained on Twitter graph dynamics cannot be directly assumed to generalize to platforms with fundamentally different graph structures (e.g., Instagram follower algorithms or Reddit forum trees) without fine-tuning.
2. **Evolving Bot Strategies:** LLM-driven autonomous agents generate dynamic, coherent content and randomize follow schedules, necessitating dynamic temporal GNNs.
3. **Graph Scalability:** For graphs with hundreds of millions of nodes, full-batch GNN message-passing is replaced with mini-batch neighbor sampling (e.g., PyG `NeighborLoader`).

---

## 📜 Dataset License & Citation
- The **MGTAB** dataset is provided under the **CC BY-NC-ND 4.0** license.
- Evaluation framework code is released under the **MIT License**.

