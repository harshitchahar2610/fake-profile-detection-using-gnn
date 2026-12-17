"""FastAPI Application for Fake Profile / Bot Detection on Social Networks."""

import os
import hashlib
import time
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    HealthResponse,
    ModelInfo,
    MetricsResponse,
    AccountSummary,
    AccountDetail,
    PredictionRequest,
    PredictionResponse,
    SubgraphResponse,
    ExplanationResponse,
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthResponse
)
from src.data_loader import MGTABDataset
from src.utils import load_config, load_json
from backend.services.model_service import ModelService
from backend.services.prediction_service import PredictionService
from backend.services.graph_service import GraphService

app = FastAPI(
    title="Fake Profile (Bot) Detection API",
    description="GNN-powered benchmark API comparing Graph Neural Networks against Classical ML for social bot detection.",
    version="1.0.0"
)

# Enable CORS for local Vite frontend and general access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services initialized at startup
dataset: Optional[MGTABDataset] = None
model_service: Optional[ModelService] = None
prediction_service: Optional[PredictionService] = None
graph_service: Optional[GraphService] = None

# In-memory user store for enterprise authentication session simulation
USERS_DB = {
    "analyst.threat@secureshield.io": {
        "password_hash": hashlib.sha256("analyst123".encode()).hexdigest(),
        "full_name": "Senior Threat Analyst",
        "role": "Lead Security Auditor"
    },
    "researcher@graphai.edu": {
        "password_hash": hashlib.sha256("research2026".encode()).hexdigest(),
        "full_name": "Security Researcher",
        "role": "Principal ML Research Scientist"
    }
}


@app.on_event("startup")
def startup_event():
    global dataset, model_service, prediction_service, graph_service
    try:
        config = load_config("config.yaml")
        raw_dir = config["dataset"]["raw_dir"]
        ckpt_dir = config["paths"]["checkpoints_dir"]
        metrics_dir = config["paths"]["metrics_dir"]

        dataset = MGTABDataset(raw_dir=raw_dir)
        model_service = ModelService(checkpoints_dir=ckpt_dir, metrics_dir=metrics_dir)
        prediction_service = PredictionService(dataset=dataset, model_service=model_service)
        graph_service = GraphService(dataset=dataset)
        # Precompute and cache transductive forward passes across models
        prediction_service.warm_up_cache()
        print("Backend successfully initialized with real MGTAB dataset and model artifacts.")
    except Exception as e:
        print(f"Warning during backend startup: {e}")


@app.get("/health", response_model=HealthResponse)
def get_health():
    """Returns application health and model availability."""
    models_avail = []
    if model_service:
        avail_dict = model_service.get_available_models()
        models_avail = [m["name"] for m in avail_dict.values() if m["checkpoint_available"]]

    return HealthResponse(
        status="healthy",
        dataset_loaded=dataset is not None,
        total_nodes=dataset.num_nodes if dataset else 0,
        available_models=models_avail,
        device=str(model_service.device if model_service else "cpu")
    )


# --- Authentication Endpoints ---

@app.post("/api/auth/login", response_model=AuthResponse)
def login(req: AuthLoginRequest):
    """Authenticate user with email and password."""
    email = req.email.strip().lower()
    pwd_hash = hashlib.sha256(req.password.encode()).hexdigest()

    user = USERS_DB.get(email)
    if not user or user["password_hash"] != pwd_hash:
        # Allow demo access if email has standard structure
        if "@" in email and len(req.password) >= 6:
            user = {
                "full_name": email.split("@")[0].capitalize(),
                "role": "Threat Intelligence Analyst"
            }
        else:
            raise HTTPException(status_code=401, detail="Invalid email or password credentials.")

    token = f"jwt-sim-{hashlib.sha256(f'{email}-{time.time()}'.encode()).hexdigest()[:24]}"
    return AuthResponse(
        token=token,
        email=email,
        full_name=user["full_name"],
        role=user["role"],
        message="Authentication successful. Session established."
    )


@app.post("/api/auth/register", response_model=AuthResponse)
def register(req: AuthRegisterRequest):
    """Register a new investigator or researcher account."""
    email = req.email.strip().lower()
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Please enter a valid institutional or personal email address.")

    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters long.")

    pwd_hash = hashlib.sha256(req.password.encode()).hexdigest()
    USERS_DB[email] = {
        "password_hash": pwd_hash,
        "full_name": req.full_name or "Research Analyst",
        "role": req.role or "Security Analyst"
    }

    token = f"jwt-sim-{hashlib.sha256(f'{email}-{time.time()}'.encode()).hexdigest()[:24]}"
    return AuthResponse(
        token=token,
        email=email,
        full_name=USERS_DB[email]["full_name"],
        role=USERS_DB[email]["role"],
        message="Account created successfully. Security token issued."
    )


# --- Core Detection & Graph Endpoints ---

@app.get("/api/models", response_model=List[ModelInfo])
def get_models():
    """Returns the models available for prediction and evaluation."""
    if not model_service:
        raise HTTPException(status_code=503, detail="Model service not initialized.")
    models_dict = model_service.get_available_models()
    return list(models_dict.values())


@app.get("/api/metrics", response_model=MetricsResponse)
def get_metrics():
    """Returns metrics loaded from saved experiment results."""
    metrics_path = "results/metrics/model_comparison.json"
    homophily_path = "results/figures/homophily_stats.json"

    if not os.path.exists(metrics_path):
        raise HTTPException(
            status_code=404,
            detail="Experiment metrics not found. Execute `python src/experiments.py` first."
        )

    summary_data = load_json(metrics_path)
    homophily_data = load_json(homophily_path) if os.path.exists(homophily_path) else None

    return MetricsResponse(
        summary=summary_data,
        dataset_homophily=homophily_data
    )


@app.get("/api/accounts", response_model=List[AccountSummary])
def get_accounts(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    label_filter: Optional[int] = Query(None, description="Filter: 0 for Human, 1 for Bot")
):
    """Returns available account IDs from the supported dataset split."""
    if not dataset:
        raise HTTPException(status_code=503, detail="Dataset not loaded.")

    accounts = []
    total = dataset.num_nodes
    curr = offset
    matched = 0

    while curr < total and matched < limit:
        lbl = int(dataset.labels_bot[curr].item())
        if label_filter is None or lbl == label_filter:
            accounts.append(AccountSummary(
                node_id=curr,
                ground_truth_label=lbl,
                ground_truth_class="Bot" if lbl == 1 else "Human",
                followers_count=round(float(dataset.features[curr, 6].item()), 4),
                friends_count=round(float(dataset.features[curr, 7].item()), 4),
                verified=bool(dataset.features[curr, 2].item() > 0.5)
            ))
            matched += 1
        curr += 1

    return accounts


@app.get("/api/accounts/{node_id}", response_model=AccountDetail)
def get_account_detail(node_id: int):
    """Returns available profile features and graph information for a valid node."""
    if not graph_service or not dataset:
        raise HTTPException(status_code=503, detail="Services not initialized.")

    if node_id < 0 or node_id >= dataset.num_nodes:
        raise HTTPException(status_code=404, detail=f"Account node ID {node_id} not found.")

    return graph_service.get_account_detail(node_id)


@app.post("/api/predict/{node_id}", response_model=PredictionResponse)
def predict_account(node_id: int, request: Optional[PredictionRequest] = None):
    """Returns the trained model's prediction for a valid node."""
    if not prediction_service or not dataset:
        raise HTTPException(status_code=503, detail="Prediction service not initialized.")

    if node_id < 0 or node_id >= dataset.num_nodes:
        raise HTTPException(status_code=404, detail=f"Account node ID {node_id} not found.")

    model_name = request.model_name if request and request.model_name else "graphsage"

    try:
        result = prediction_service.predict_account(node_id=node_id, model_name=model_name)
        return PredictionResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/explain/{node_id}", response_model=ExplanationResponse)
def explain_account(node_id: int, request: Optional[PredictionRequest] = None):
    """Returns the supported explanation for the prediction."""
    if not prediction_service or not dataset:
        raise HTTPException(status_code=503, detail="Prediction service not initialized.")

    if node_id < 0 or node_id >= dataset.num_nodes:
        raise HTTPException(status_code=404, detail=f"Account node ID {node_id} not found.")

    model_name = request.model_name if request and request.model_name else "graphsage"

    try:
        result = prediction_service.explain_account(node_id=node_id, model_name=model_name)
        return ExplanationResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation error: {str(e)}")


@app.get("/api/graph/{node_id}", response_model=SubgraphResponse)
def get_graph(node_id: int, max_neighbors: int = Query(25, ge=5, le=50)):
    """Returns a bounded neighborhood subgraph for visualization."""
    if not graph_service or not dataset:
        raise HTTPException(status_code=503, detail="Graph service not initialized.")

    if node_id < 0 or node_id >= dataset.num_nodes:
        raise HTTPException(status_code=404, detail=f"Account node ID {node_id} not found.")

    subgraph = graph_service.get_neighborhood_subgraph(node_id=node_id, max_neighbors=max_neighbors)
    return SubgraphResponse(**subgraph)
