# backend/services/vector_store.py
import uuid
import json
import os
import chromadb
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "violation_cases"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def get_default_collection():
    """获取本地持久化 ChromaDB collection（正式使用）。"""
    chroma_path = os.path.join(os.path.dirname(__file__), "..", "..", "chroma_db")
    client = chromadb.PersistentClient(path=os.path.abspath(chroma_path))
    return client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_case(
    text: str,
    content_type: str,
    category: str,
    collection=None,
    case_id: str = None,
) -> str:
    """添加一条违规样本到向量库，返回文档 ID。"""
    if collection is None:
        collection = get_default_collection()
    model = get_embedding_model()
    embedding = model.encode([text])[0].tolist()
    doc_id = case_id or str(uuid.uuid4())
    collection.add(
        ids=[doc_id],
        embeddings=[embedding],
        documents=[text],
        metadatas=[{"type": content_type, "category": category}],
    )
    return doc_id


def search_similar(text: str, n_results: int = 3, collection=None) -> list[dict]:
    """检索与输入文本最相似的违规案例，返回列表，每项含 text/type/category/similarity。"""
    if collection is None:
        collection = get_default_collection()
    count = collection.count()
    if count == 0:
        return []
    model = get_embedding_model()
    embedding = model.encode([text])[0].tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(n_results, count),
    )
    cases = []
    if results["documents"] and results["documents"][0]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # chromadb cosine distance: 0=完全相同, 1=正交, 2=完全相反
            # similarity = 1 - distance，限制在 [0, 1]
            similarity = round(max(0.0, 1.0 - dist), 4)
            cases.append({
                "text": doc,
                "type": meta.get("type"),
                "category": meta.get("category"),
                "similarity": similarity,
            })
    return cases


def get_all_cases(collection=None) -> list[dict]:
    """返回向量库中所有样本（text / type / category）。"""
    if collection is None:
        collection = get_default_collection()
    count = collection.count()
    if count == 0:
        return []
    results = collection.get(include=["documents", "metadatas"])
    cases = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        cases.append({
            "text": doc,
            "type": meta.get("type"),
            "category": meta.get("category"),
        })
    return cases


def get_count(collection=None) -> int:
    """返回当前向量库中的样本数量。"""
    if collection is None:
        collection = get_default_collection()
    return collection.count()


def seed_from_file(filepath: str, collection=None):
    """从 JSON 文件批量播种违规样本，使用确定性 ID 避免重复播种。"""
    if collection is None:
        collection = get_default_collection()
    with open(filepath, "r", encoding="utf-8") as f:
        cases = json.load(f)
    for i, case in enumerate(cases):
        try:
            add_case(
                text=case["text"],
                content_type=case["type"],
                category=case["category"],
                collection=collection,
                case_id=f"seed_{i}",
            )
        except Exception:
            pass  # ID 已存在，跳过
