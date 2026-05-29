# backend/main.py
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from backend.workflow.graph import moderation_graph
from backend.services.vector_store import add_case, search_similar, get_count, get_all_cases, seed_from_file


def _seed_if_needed():
    """仅在 collection 为空时播种初始样本，避免重复。"""
    if get_count() == 0:
        seed_path = os.path.join(os.path.dirname(__file__), "data", "seed_cases.json")
        if os.path.exists(seed_path):
            seed_from_file(seed_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _seed_if_needed()
    yield


app = FastAPI(title="内容安全审核 API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ModerateRequest(BaseModel):
    text: str
    content_type: str = "comment"  # "nickname" | "comment"


class AddCaseRequest(BaseModel):
    text: str
    content_type: str
    category: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "provider": os.getenv("LLM_PROVIDER", "deepseek"),
        "sample_count": get_count(),
    }


@app.post("/moderate")
def moderate(req: ModerateRequest):
    initial_state = {
        "input_text": req.text,
        "content_type": req.content_type,
        "cleaned_text": "",
        "retrieved_cases": [],
        "llm_result": {},
        "workflow_trace": [],
        "token_usage": {},
        "error": "",
    }
    return moderation_graph.invoke(initial_state)


@app.post("/cases")
def add_violation_case(req: AddCaseRequest):
    case_id = add_case(req.text, req.content_type, req.category)
    return {"id": case_id, "message": "样本已添加到向量库"}


@app.get("/cases/search")
def search_cases(q: str, n: int = 3):
    return {"results": search_similar(q, n_results=n)}


@app.get("/cases")
def list_cases():
    return {"cases": get_all_cases()}
