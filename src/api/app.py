from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import time
from src.router.heuristic import HeuristicRouter
from src.router.gnn import GNNRouter
from src.models.gemma_270m import Gemma270M
from src.models.gemma_1b import Gemma1B
from src.config import SMALL_MODEL_ID, LARGE_MODEL_ID, ROUTER_MODEL_PATH

app = FastAPI(title="Adaptive LLM Router API")

# Initialize models and routers
# In production, these should be loaded lazily or via dependency injection
try:
    small_model = Gemma270M(model_id=SMALL_MODEL_ID)
    large_model = Gemma1B(model_id=LARGE_MODEL_ID)

    # Choose your router here.
    # For now, we default to the heuristic router until the GNN is trained.
    router = HeuristicRouter(threshold=20)
    # router = GNNRouter(model_path=ROUTER_MODEL_PATH)
except Exception as e:
    print(f"Error initializing models/router: {e}")

class QueryRequest(BaseModel):
    query: str
    max_tokens: Optional[int] = 100

class QueryResponse(BaseModel):
    query: str
    response: str
    model_used: str
    latency_ms: float

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/generate", response_model=QueryResponse)
def generate_response(request: QueryRequest):
    start_time = time.time()

    # 1. Route the query
    model_choice = router.route(request.query)

    # 2. Select the model
    if model_choice == "small":
        model = small_model
    else:
        model = large_model

    # 3. Generate response
    response_text = model.generate(request.query, max_new_tokens=request.max_tokens)

    end_time = time.time()
    latency = (end_time - start_time) * 1000

    return {
        "query": request.query,
        "response": response_text,
        "model_used": model_choice,
        "latency_ms": latency
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
