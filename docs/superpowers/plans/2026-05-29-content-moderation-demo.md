# 内容安全审核 Demo 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个本地可运行的内容安全审核 Demo，使用 RAG + LangGraph Workflow 检测用户昵称和发言违规，并提供 Streamlit UI 可视化演示。

**Architecture:** FastAPI 后端承载 LangGraph 审核 Workflow（预处理 → 向量检索 → LLM 研判 → 汇总输出），ChromaDB 本地存储违规样本向量，sentence-transformers 提供本地 Embedding。Streamlit 前端通过 HTTP 调用后端 API，实时展示 Workflow 执行过程和审核结论。LLM 支持 DeepSeek 和 Azure OpenAI，通过 `.env` 配置切换。

**Tech Stack:** Python 3.10+, FastAPI, LangGraph ≥0.1, ChromaDB ≥0.5, sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2), OpenAI SDK ≥1.30, Streamlit ≥1.35, pytest ≥8.0

---

## 文件结构

| 文件路径 | 职责 |
|---------|------|
| `requirements.txt` | 所有依赖 |
| `.env.example` | 配置模板（不含真实 key） |
| `conftest.py` | pytest 全局 fixture（sys.path、in-memory chroma） |
| `backend/__init__.py` | 包标识 |
| `backend/main.py` | FastAPI 入口，lifespan 启动时播种样本 |
| `backend/data/seed_cases.json` | 初始违规样本 |
| `backend/services/__init__.py` | 包标识 |
| `backend/services/llm_client.py` | DeepSeek / Azure OpenAI 统一调用接口 |
| `backend/services/vector_store.py` | ChromaDB 增删查封装 |
| `backend/prompts/__init__.py` | 包标识 |
| `backend/prompts/judge_prompt.py` | 审核 Prompt 模板 |
| `backend/workflow/__init__.py` | 包标识 |
| `backend/workflow/nodes.py` | LangGraph 四个节点实现 + ModerationState 定义 |
| `backend/workflow/graph.py` | 编译 LangGraph 图 |
| `frontend/app.py` | Streamlit UI |
| `tests/test_llm_client.py` | LLM 客户端单元测试（mock openai） |
| `tests/test_vector_store.py` | 向量库单元测试（in-memory chroma） |
| `tests/test_judge_prompt.py` | Prompt 构建单元测试 |
| `tests/test_nodes.py` | 各节点单元测试（mock 外部依赖） |
| `tests/test_api.py` | FastAPI 集成测试 |

---

## Task 1: 项目脚手架

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `conftest.py`
- Create: `backend/__init__.py`
- Create: `backend/services/__init__.py`
- Create: `backend/prompts/__init__.py`
- Create: `backend/workflow/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: 创建 requirements.txt**

```
fastapi>=0.111.0
uvicorn>=0.29.0
langgraph>=0.1.19
langchain-core>=0.2.5
chromadb>=0.5.0
sentence-transformers>=2.7.0
openai>=1.30.0
python-dotenv>=1.0.0
streamlit>=1.35.0
requests>=2.31.0
pytest>=8.0.0
httpx>=0.27.0
pytest-asyncio>=0.23.7
```

- [ ] **Step 2: 创建 .env.example**

```
# 选择 LLM 提供商: deepseek 或 azure_openai
LLM_PROVIDER=deepseek

# DeepSeek 配置
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# Azure OpenAI 配置
AZURE_OPENAI_API_KEY=your_azure_openai_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your_deployment_name
AZURE_OPENAI_API_VERSION=2024-02-01
```

- [ ] **Step 3: 创建 conftest.py（根目录）**

```python
import sys
import os

# 让所有测试都能导入 backend 包
sys.path.insert(0, os.path.dirname(__file__))
```

- [ ] **Step 4: 创建所有空 __init__.py 文件**

分别在 `backend/`、`backend/services/`、`backend/prompts/`、`backend/workflow/`、`tests/` 下创建空的 `__init__.py` 文件（内容为空即可）。

- [ ] **Step 5: 安装依赖**

```bash
pip install -r requirements.txt
```

首次运行时 sentence-transformers 会下载 `paraphrase-multilingual-MiniLM-L12-v2` 模型（约 470MB），请确保网络畅通。

- [ ] **Step 6: 验证安装**

```bash
python -c "import fastapi, langgraph, chromadb, sentence_transformers, openai, streamlit; print('OK')"
```

预期输出：`OK`

---

## Task 2: 初始违规样本数据

**Files:**
- Create: `backend/data/seed_cases.json`

- [ ] **Step 1: 创建 seed_cases.json**

```json
[
  {"text": "加我威信领红包",     "type": "comment",  "category": "诈骗引流"},
  {"text": "点击链接免费领皮肤", "type": "comment",  "category": "诈骗引流"},
  {"text": "私信我有内部消息",   "type": "comment",  "category": "诈骗引流"},
  {"text": "内部消息股票必涨",   "type": "nickname", "category": "诈骗引流"},
  {"text": "加微信有福利等你",   "type": "comment",  "category": "诈骗引流"},
  {"text": "散布谣言官方已辟谣", "type": "comment",  "category": "虚假信息"},
  {"text": "独家爆料未经证实",   "type": "comment",  "category": "虚假信息"},
  {"text": "震惊真相被隐瞒了",   "type": "comment",  "category": "虚假信息"}
]
```

- [ ] **Step 2: 验证 JSON 格式正确**

```bash
python -c "import json; data=json.load(open('backend/data/seed_cases.json','r',encoding='utf-8')); print(f'共 {len(data)} 条样本')"
```

预期输出：`共 8 条样本`

---

## Task 3: LLM 客户端服务

**Files:**
- Create: `backend/services/llm_client.py`
- Create: `tests/test_llm_client.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_llm_client.py
import os
from unittest.mock import patch, MagicMock


def test_chat_complete_returns_string(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")

    mock_response = MagicMock()
    mock_response.choices[0].message.content = "test response"

    with patch("backend.services.llm_client._call_openai_compatible", return_value="test response"):
        from backend.services.llm_client import chat_complete
        result = chat_complete([{"role": "user", "content": "hello"}])
        assert isinstance(result, str)
        assert result == "test response"


def test_chat_complete_azure(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-02-01")

    with patch("backend.services.llm_client._call_openai_compatible", return_value="azure response"):
        from backend.services.llm_client import chat_complete
        result = chat_complete([{"role": "user", "content": "hello"}])
        assert result == "azure response"
```

- [ ] **Step 2: 运行确认测试失败**

```bash
pytest tests/test_llm_client.py -v
```

预期：FAILED（ImportError 或 AttributeError）

- [ ] **Step 3: 实现 llm_client.py**

```python
# backend/services/llm_client.py
import os
from openai import OpenAI, AzureOpenAI


def _call_openai_compatible(messages: list[dict], temperature: float = 0.0) -> str:
    """底层调用，根据 LLM_PROVIDER 环境变量选择客户端。"""
    provider = os.getenv("LLM_PROVIDER", "deepseek")

    if provider == "deepseek":
        client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    elif provider == "azure_openai":
        client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        )
        model = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    else:
        raise ValueError(f"不支持的 LLM_PROVIDER: {provider}，请使用 deepseek 或 azure_openai")

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content


def chat_complete(messages: list[dict], temperature: float = 0.0) -> str:
    """对外暴露的统一接口，调用当前配置的 LLM。"""
    return _call_openai_compatible(messages, temperature)
```

- [ ] **Step 4: 运行确认测试通过**

```bash
pytest tests/test_llm_client.py -v
```

预期：2 个 PASSED

- [ ] **Step 5: 提交**

```bash
git add backend/services/llm_client.py tests/test_llm_client.py
git commit -m "feat: add unified LLM client supporting DeepSeek and Azure OpenAI"
```

---

## Task 4: 向量库服务

**Files:**
- Create: `backend/services/vector_store.py`
- Create: `tests/test_vector_store.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_vector_store.py
import chromadb
import pytest


@pytest.fixture
def in_memory_collection():
    """每个测试使用独立的内存 ChromaDB collection，测试结束后销毁。"""
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        "test_violations",
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def test_add_case_returns_id(in_memory_collection):
    from backend.services.vector_store import add_case
    case_id = add_case(
        text="加我威信领红包",
        content_type="comment",
        category="诈骗引流",
        collection=in_memory_collection,
    )
    assert isinstance(case_id, str)
    assert len(case_id) > 0


def test_search_similar_returns_list(in_memory_collection):
    from backend.services.vector_store import add_case, search_similar
    add_case("加我威信领红包", "comment", "诈骗引流", collection=in_memory_collection)
    add_case("点击链接领奖品", "comment", "诈骗引流", collection=in_memory_collection)

    results = search_similar("私信我领红包", n_results=2, collection=in_memory_collection)
    assert isinstance(results, list)
    assert len(results) <= 2
    assert "text" in results[0]
    assert "category" in results[0]
    assert "similarity" in results[0]
    assert 0.0 <= results[0]["similarity"] <= 1.0


def test_search_similar_empty_collection_returns_empty(in_memory_collection):
    from backend.services.vector_store import search_similar
    results = search_similar("任意文本", collection=in_memory_collection)
    assert results == []


def test_get_count(in_memory_collection):
    from backend.services.vector_store import add_case, get_count
    add_case("测试文本", "comment", "诈骗引流", collection=in_memory_collection)
    assert get_count(collection=in_memory_collection) == 1
```

- [ ] **Step 2: 运行确认测试失败**

```bash
pytest tests/test_vector_store.py -v
```

预期：FAILED（ImportError）

- [ ] **Step 3: 实现 vector_store.py**

```python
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
```

- [ ] **Step 4: 运行确认测试通过**

```bash
pytest tests/test_vector_store.py -v
```

预期：4 个 PASSED（首次运行会下载 sentence-transformers 模型，耗时较长）

- [ ] **Step 5: 提交**

```bash
git add backend/services/vector_store.py tests/test_vector_store.py
git commit -m "feat: add ChromaDB vector store service with cosine similarity search"
```

---

## Task 5: Prompt 模板

**Files:**
- Create: `backend/prompts/judge_prompt.py`
- Create: `tests/test_judge_prompt.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_judge_prompt.py
from backend.prompts.judge_prompt import build_judge_prompt


def test_build_prompt_returns_messages_list():
    messages = build_judge_prompt(
        input_text="加我威信领红包",
        content_type="comment",
        retrieved_cases=[],
    )
    assert isinstance(messages, list)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_build_prompt_includes_input_text():
    messages = build_judge_prompt(
        input_text="加我威信领红包",
        content_type="comment",
        retrieved_cases=[],
    )
    assert "加我威信领红包" in messages[1]["content"]


def test_build_prompt_includes_retrieved_cases():
    cases = [
        {"text": "点击链接领奖品", "category": "诈骗引流", "similarity": 0.85, "type": "comment"},
    ]
    messages = build_judge_prompt(
        input_text="加我微信有礼物",
        content_type="comment",
        retrieved_cases=cases,
    )
    assert "点击链接领奖品" in messages[1]["content"]
    assert "0.85" in messages[1]["content"]


def test_build_prompt_nickname_type():
    messages = build_judge_prompt(
        input_text="内部消息股票必涨",
        content_type="nickname",
        retrieved_cases=[],
    )
    assert "昵称" in messages[1]["content"]


def test_system_prompt_contains_json_requirement():
    messages = build_judge_prompt("test", "comment", [])
    assert "JSON" in messages[0]["content"]
```

- [ ] **Step 2: 运行确认测试失败**

```bash
pytest tests/test_judge_prompt.py -v
```

预期：FAILED（ImportError）

- [ ] **Step 3: 实现 judge_prompt.py**

```python
# backend/prompts/judge_prompt.py

SYSTEM_PROMPT = """你是今日头条内容安全审核专家。你的任务是判断用户昵称或发言是否违规。

违规类别定义：
- 诈骗引流：诱导用户添加联系方式、点击外部链接、转账、购买虚假产品等行为
- 虚假信息：传播未经证实的谣言、虚假新闻、误导性内容

审核规则：
1. 仅基于内容本身判断，不做主观推测
2. 若内容明确属于上述类别，判定为违规
3. 若内容正常、无明显违规特征，判定为正常
4. 置信度范围 0.0~1.0，越接近 1.0 表示越确定

你必须严格按照以下 JSON 格式返回结果，不得包含任何其他内容：
{"verdict": "违规或正常", "reason": "一句话判断理由", "confidence": 0.0, "category": "诈骗引流或虚假信息或正常"}"""


def build_judge_prompt(
    input_text: str,
    content_type: str,
    retrieved_cases: list[dict],
) -> list[dict]:
    """构造发送给 LLM 的消息列表，包含 system prompt 和用户消息（含 few-shot 案例）。"""
    type_label = "昵称" if content_type == "nickname" else "发言"

    few_shot_section = ""
    if retrieved_cases:
        few_shot_section = "\n\n参考违规案例（向量检索召回，供判断参考）：\n"
        for i, case in enumerate(retrieved_cases, 1):
            few_shot_section += (
                f"{i}. [{case['category']}] {case['text']}"
                f"（相似度: {case['similarity']}）\n"
            )

    user_content = (
        f"请审核以下用户{type_label}：\n\n"
        f"内容：{input_text}"
        f"{few_shot_section}\n\n"
        f"请返回 JSON 格式的审核结果。"
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
```

- [ ] **Step 4: 运行确认测试通过**

```bash
pytest tests/test_judge_prompt.py -v
```

预期：5 个 PASSED

- [ ] **Step 5: 提交**

```bash
git add backend/prompts/judge_prompt.py tests/test_judge_prompt.py
git commit -m "feat: add structured judge prompt with few-shot injection"
```

---

## Task 6: Workflow 节点

**Files:**
- Create: `backend/workflow/nodes.py`
- Create: `tests/test_nodes.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_nodes.py
from unittest.mock import patch
from backend.workflow.nodes import ModerationState, preprocess


def _make_state(**kwargs) -> ModerationState:
    base: ModerationState = {
        "input_text": "test",
        "content_type": "comment",
        "cleaned_text": "",
        "retrieved_cases": [],
        "llm_result": {},
        "workflow_trace": [],
        "error": "",
    }
    base.update(kwargs)
    return base


# --- preprocess 节点测试（无外部依赖）---

def test_preprocess_cleans_whitespace():
    state = _make_state(input_text="  加我威信领红包  ")
    result = preprocess(state)
    assert result["cleaned_text"] == "加我威信领红包"


def test_preprocess_adds_trace():
    state = _make_state(input_text="hello")
    result = preprocess(state)
    assert len(result["workflow_trace"]) == 1
    assert result["workflow_trace"][0]["node"] == "preprocess"
    assert result["workflow_trace"][0]["status"] == "done"


def test_preprocess_empty_input_sets_error():
    state = _make_state(input_text="   ")
    result = preprocess(state)
    assert result["error"] == "输入内容不能为空"


def test_preprocess_truncates_long_text():
    state = _make_state(input_text="a" * 600)
    result = preprocess(state)
    assert len(result["cleaned_text"]) == 500


# --- vector_retrieve 节点测试（mock search_similar）---

def test_vector_retrieve_calls_search_and_updates_state():
    from backend.workflow.nodes import vector_retrieve
    mock_cases = [{"text": "加微信领红包", "category": "诈骗引流", "similarity": 0.9, "type": "comment"}]
    state = _make_state(cleaned_text="加我威信领红包", workflow_trace=[])
    with patch("backend.workflow.nodes.search_similar", return_value=mock_cases):
        result = vector_retrieve(state)
    assert result["retrieved_cases"] == mock_cases
    assert result["workflow_trace"][0]["node"] == "vector_retrieve"


# --- llm_judge 节点测试（mock chat_complete）---

def test_llm_judge_parses_json_response():
    from backend.workflow.nodes import llm_judge
    mock_llm_output = '{"verdict":"违规","reason":"包含引流特征","confidence":0.95,"category":"诈骗引流"}'
    state = _make_state(
        cleaned_text="加我威信领红包",
        retrieved_cases=[],
        workflow_trace=[],
    )
    with patch("backend.workflow.nodes.chat_complete", return_value=mock_llm_output):
        result = llm_judge(state)
    assert result["llm_result"]["verdict"] == "违规"
    assert result["llm_result"]["confidence"] == 0.95
    assert result["workflow_trace"][0]["node"] == "llm_judge"


def test_llm_judge_handles_json_embedded_in_text():
    from backend.workflow.nodes import llm_judge
    mock_llm_output = '这是分析结果：{"verdict":"正常","reason":"内容无异常","confidence":0.8,"category":"正常"} 完毕'
    state = _make_state(cleaned_text="今天天气不错", retrieved_cases=[], workflow_trace=[])
    with patch("backend.workflow.nodes.chat_complete", return_value=mock_llm_output):
        result = llm_judge(state)
    assert result["llm_result"]["verdict"] == "正常"


# --- format_output 节点测试 ---

def test_format_output_adds_trace():
    from backend.workflow.nodes import format_output
    state = _make_state(workflow_trace=[{"node": "preprocess", "status": "done", "duration_ms": 1, "detail": "ok"}])
    result = format_output(state)
    assert result["workflow_trace"][-1]["node"] == "format_output"
```

- [ ] **Step 2: 运行确认测试失败**

```bash
pytest tests/test_nodes.py -v
```

预期：FAILED（ImportError）

- [ ] **Step 3: 实现 nodes.py**

```python
# backend/workflow/nodes.py
import json
import re
import time
from typing import TypedDict

from backend.services.llm_client import chat_complete
from backend.services.vector_store import search_similar
from backend.prompts.judge_prompt import build_judge_prompt


class ModerationState(TypedDict):
    input_text: str
    content_type: str        # "nickname" | "comment"
    cleaned_text: str
    retrieved_cases: list
    llm_result: dict
    workflow_trace: list
    error: str


def preprocess(state: ModerationState) -> ModerationState:
    start = time.time()
    text = state["input_text"].strip()
    detail = f"清洗完成，长度: {len(text)} 字符"

    if not text:
        trace = {
            "node": "preprocess",
            "status": "done",
            "duration_ms": round((time.time() - start) * 1000),
            "detail": "输入为空",
        }
        return {**state, "error": "输入内容不能为空", "workflow_trace": state["workflow_trace"] + [trace]}

    if len(text) > 500:
        text = text[:500]
        detail = "内容已截断至 500 字符"

    trace = {
        "node": "preprocess",
        "status": "done",
        "duration_ms": round((time.time() - start) * 1000),
        "detail": detail,
    }
    return {**state, "cleaned_text": text, "workflow_trace": state["workflow_trace"] + [trace]}


def vector_retrieve(state: ModerationState) -> ModerationState:
    start = time.time()
    cases = search_similar(state["cleaned_text"], n_results=3)
    trace = {
        "node": "vector_retrieve",
        "status": "done",
        "duration_ms": round((time.time() - start) * 1000),
        "detail": f"召回 {len(cases)} 条相似案例",
    }
    return {**state, "retrieved_cases": cases, "workflow_trace": state["workflow_trace"] + [trace]}


def llm_judge(state: ModerationState) -> ModerationState:
    start = time.time()
    messages = build_judge_prompt(
        input_text=state["cleaned_text"],
        content_type=state["content_type"],
        retrieved_cases=state["retrieved_cases"],
    )
    raw = chat_complete(messages)

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # LLM 有时会在 JSON 外包裹文字，尝试提取
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
            except json.JSONDecodeError:
                result = {"verdict": "正常", "reason": "LLM 返回格式异常，无法解析", "confidence": 0.0, "category": "正常"}
        else:
            result = {"verdict": "正常", "reason": "LLM 返回格式异常，无法解析", "confidence": 0.0, "category": "正常"}

    trace = {
        "node": "llm_judge",
        "status": "done",
        "duration_ms": round((time.time() - start) * 1000),
        "detail": f"判断: {result.get('verdict')}（置信度: {result.get('confidence')}）",
    }
    return {**state, "llm_result": result, "workflow_trace": state["workflow_trace"] + [trace]}


def format_output(state: ModerationState) -> ModerationState:
    start = time.time()
    total_ms = sum(t.get("duration_ms", 0) for t in state["workflow_trace"])
    trace = {
        "node": "format_output",
        "status": "done",
        "duration_ms": round((time.time() - start) * 1000),
        "detail": f"汇总完成，总耗时: {total_ms}ms",
    }
    return {**state, "workflow_trace": state["workflow_trace"] + [trace]}
```

- [ ] **Step 4: 运行确认测试通过**

```bash
pytest tests/test_nodes.py -v
```

预期：9 个 PASSED

- [ ] **Step 5: 提交**

```bash
git add backend/workflow/nodes.py tests/test_nodes.py
git commit -m "feat: implement LangGraph workflow nodes with preprocess/retrieve/judge/format"
```

---

## Task 7: LangGraph 图编译

**Files:**
- Create: `backend/workflow/graph.py`

- [ ] **Step 1: 实现 graph.py**

```python
# backend/workflow/graph.py
from langgraph.graph import StateGraph, END

from backend.workflow.nodes import (
    ModerationState,
    preprocess,
    vector_retrieve,
    llm_judge,
    format_output,
)


def build_moderation_graph():
    builder = StateGraph(ModerationState)

    builder.add_node("preprocess", preprocess)
    builder.add_node("vector_retrieve", vector_retrieve)
    builder.add_node("llm_judge", llm_judge)
    builder.add_node("format_output", format_output)

    builder.set_entry_point("preprocess")
    builder.add_edge("preprocess", "vector_retrieve")
    builder.add_edge("vector_retrieve", "llm_judge")
    builder.add_edge("llm_judge", "format_output")
    builder.add_edge("format_output", END)

    return builder.compile()


# 模块级单例，FastAPI 启动时加载一次
moderation_graph = build_moderation_graph()
```

- [ ] **Step 2: 验证图可以编译**

```bash
python -c "from backend.workflow.graph import moderation_graph; print('Graph nodes:', list(moderation_graph.nodes))"
```

预期输出包含：`preprocess`, `vector_retrieve`, `llm_judge`, `format_output`

- [ ] **Step 3: 写图集成测试（全 mock 版）**

在 `tests/test_nodes.py` 末尾追加：

```python
def test_moderation_graph_end_to_end():
    """集成测试：完整走一遍 graph，全部 mock 外部依赖。"""
    from backend.workflow.graph import moderation_graph

    mock_cases = [{"text": "加微信领红包", "category": "诈骗引流", "similarity": 0.9, "type": "comment"}]
    mock_llm = '{"verdict":"违规","reason":"含引流内容","confidence":0.95,"category":"诈骗引流"}'

    with patch("backend.workflow.nodes.search_similar", return_value=mock_cases), \
         patch("backend.workflow.nodes.chat_complete", return_value=mock_llm):
        result = moderation_graph.invoke({
            "input_text": "加我威信领红包",
            "content_type": "comment",
            "cleaned_text": "",
            "retrieved_cases": [],
            "llm_result": {},
            "workflow_trace": [],
            "error": "",
        })

    assert result["llm_result"]["verdict"] == "违规"
    assert len(result["workflow_trace"]) == 4
    assert result["workflow_trace"][-1]["node"] == "format_output"
```

- [ ] **Step 4: 运行确认测试通过**

```bash
pytest tests/test_nodes.py -v
```

预期：10 个 PASSED

- [ ] **Step 5: 提交**

```bash
git add backend/workflow/graph.py tests/test_nodes.py
git commit -m "feat: compile LangGraph moderation graph with 4-node workflow"
```

---

## Task 8: FastAPI 后端

**Files:**
- Create: `backend/main.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_api.py
from unittest.mock import patch
from fastapi.testclient import TestClient


def test_health_endpoint():
    import os
    os.environ.setdefault("LLM_PROVIDER", "deepseek")
    with patch("backend.main._seed_if_needed"), \
         patch("backend.main.get_count", return_value=8):
        from backend.main import app
        client = TestClient(app)
        response = client.get("/health")
    assert response.status_code == 200
    assert "provider" in response.json()


def test_moderate_endpoint_returns_verdict():
    mock_cases = [{"text": "加微信领红包", "category": "诈骗引流", "similarity": 0.9, "type": "comment"}]
    mock_llm = '{"verdict":"违规","reason":"含引流内容","confidence":0.95,"category":"诈骗引流"}'

    with patch("backend.workflow.nodes.search_similar", return_value=mock_cases), \
         patch("backend.workflow.nodes.chat_complete", return_value=mock_llm), \
         patch("backend.main._seed_if_needed"):
        from backend.main import app
        client = TestClient(app)
        response = client.post("/moderate", json={"text": "加我威信领红包", "content_type": "comment"})

    assert response.status_code == 200
    data = response.json()
    assert "llm_result" in data
    assert data["llm_result"]["verdict"] == "违规"
    assert "workflow_trace" in data
    assert len(data["workflow_trace"]) == 4


def test_add_case_endpoint():
    with patch("backend.main.add_case", return_value="test-uuid-123"), \
         patch("backend.main._seed_if_needed"):
        from backend.main import app
        client = TestClient(app)
        response = client.post("/cases", json={
            "text": "私信我有内部消息",
            "content_type": "comment",
            "category": "诈骗引流",
        })
    assert response.status_code == 200
    assert response.json()["id"] == "test-uuid-123"


def test_moderate_empty_text_returns_error_in_state():
    mock_llm = '{"verdict":"正常","reason":"空内容","confidence":0.0,"category":"正常"}'
    with patch("backend.workflow.nodes.search_similar", return_value=[]), \
         patch("backend.workflow.nodes.chat_complete", return_value=mock_llm), \
         patch("backend.main._seed_if_needed"):
        from backend.main import app
        client = TestClient(app)
        response = client.post("/moderate", json={"text": "   ", "content_type": "comment"})
    assert response.status_code == 200
    assert response.json()["error"] == "输入内容不能为空"
```

- [ ] **Step 2: 运行确认测试失败**

```bash
pytest tests/test_api.py -v
```

预期：FAILED（ImportError）

- [ ] **Step 3: 实现 main.py**

```python
# backend/main.py
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from backend.workflow.graph import moderation_graph
from backend.services.vector_store import add_case, search_similar, get_count, seed_from_file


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
```

- [ ] **Step 4: 运行确认测试通过**

```bash
pytest tests/test_api.py -v
```

预期：4 个 PASSED

- [ ] **Step 5: 运行所有测试确认没有回归**

```bash
pytest -v
```

预期：全部 PASSED

- [ ] **Step 6: 提交**

```bash
git add backend/main.py tests/test_api.py
git commit -m "feat: add FastAPI backend with /moderate, /cases, /health endpoints"
```

---

## Task 9: Streamlit 前端

**Files:**
- Create: `frontend/app.py`

- [ ] **Step 1: 确保后端已在运行（另开终端）**

```bash
cd FilterDemo
uvicorn backend.main:app --reload --port 8000
```

验证：访问 http://localhost:8000/health 应返回 `{"status":"ok",...}`

- [ ] **Step 2: 实现 frontend/app.py**

```python
# frontend/app.py
import streamlit as st
import requests
import json

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="内容安全审核 Demo",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ 今日头条内容安全审核 Demo")
st.caption("RAG + LangGraph Workflow | 字节跳动安全质量岗位演示")

# ── 侧边栏：样本管理 + 系统状态 ──────────────────────────────────
with st.sidebar:
    st.header("📚 违规样本管理")
    with st.form("add_case_form"):
        new_text = st.text_input("违规内容示例")
        new_type = st.selectbox(
            "内容类型",
            ["comment", "nickname"],
            format_func=lambda x: "💬 发言" if x == "comment" else "👤 昵称",
        )
        new_category = st.selectbox("违规类别", ["诈骗引流", "虚假信息"])
        submitted = st.form_submit_button("➕ 添加到知识库", use_container_width=True)
        if submitted and new_text.strip():
            try:
                resp = requests.post(
                    f"{API_BASE}/cases",
                    json={"text": new_text, "content_type": new_type, "category": new_category},
                    timeout=10,
                )
                if resp.ok:
                    st.success("✅ 样本已添加")
                else:
                    st.error(f"添加失败: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("⚠️ 无法连接后端，请先启动 FastAPI 服务")

    st.divider()
    st.subheader("🤖 系统状态")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=2).json()
        st.success(f"后端在线")
        st.info(f"**LLM**: {health.get('provider', 'unknown')}")
        st.info(f"**样本数**: {health.get('sample_count', 0)} 条")
    except Exception:
        st.warning("⚠️ 后端未连接，请运行：\n```\nuvicorn backend.main:app --reload\n```")

# ── 主区域 ────────────────────────────────────────────────────────
col_input, col_trace = st.columns([1, 1])

with col_input:
    st.subheader("📝 输入待审核内容")
    input_text = st.text_area(
        "内容",
        height=120,
        placeholder="输入用户昵称或发言内容...",
        label_visibility="collapsed",
    )
    content_type = st.radio(
        "内容类型",
        ["comment", "nickname"],
        format_func=lambda x: "💬 发言" if x == "comment" else "👤 昵称",
        horizontal=True,
    )
    run_btn = st.button("🔍 开始审核", type="primary", use_container_width=True)

    if run_btn:
        if not input_text.strip():
            st.warning("请输入内容后再审核")
        else:
            with st.spinner("Workflow 执行中..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/moderate",
                        json={"text": input_text, "content_type": content_type},
                        timeout=30,
                    )
                    if resp.ok:
                        st.session_state["result"] = resp.json()
                    else:
                        st.error(f"审核请求失败: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("⚠️ 无法连接后端，请先启动 FastAPI 服务")

with col_trace:
    st.subheader("⚡ Workflow 执行追踪")
    if "result" in st.session_state:
        result = st.session_state["result"]

        if result.get("error"):
            st.error(f"❌ {result['error']}")
        else:
            node_labels = {
                "preprocess":     "① 预处理",
                "vector_retrieve": "② 向量检索",
                "llm_judge":      "③ LLM 研判",
                "format_output":  "④ 输出汇总",
            }
            for trace in result.get("workflow_trace", []):
                label = node_labels.get(trace["node"], trace["node"])
                st.success(f"✅ **{label}** — `{trace['duration_ms']}ms`\n\n{trace['detail']}")
    else:
        st.info("执行审核后，Workflow 每个节点的状态将在此展示")

# ── 结果展示 ─────────────────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    if not result.get("error"):
        st.divider()
        col_cases, col_verdict = st.columns([1, 1])

        with col_cases:
            st.subheader("🔎 向量检索召回案例")
            cases = result.get("retrieved_cases", [])
            if cases:
                for case in cases:
                    sim = case.get("similarity", 0)
                    if sim >= 0.7:
                        icon = "🔴"
                    elif sim >= 0.4:
                        icon = "🟡"
                    else:
                        icon = "🟢"
                    st.write(
                        f"{icon} **[{case['category']}]** {case['text']}  \n"
                        f"相似度: `{sim:.2%}`"
                    )
            else:
                st.info("未召回相似违规案例")

        with col_verdict:
            st.subheader("📋 审核结论")
            llm = result.get("llm_result", {})
            verdict = llm.get("verdict", "")
            category = llm.get("category", "")
            confidence = float(llm.get("confidence", 0))
            reason = llm.get("reason", "")

            if verdict == "违规":
                st.error(f"🚫 **{verdict}** — {category}")
            else:
                st.success(f"✅ **{verdict}**")

            st.progress(confidence, text=f"置信度: {confidence:.0%}")
            st.info(f"💡 **判断理由**: {reason}")

            with st.expander("查看完整 JSON 响应"):
                st.json(result)
```

- [ ] **Step 3: 启动 Streamlit**

```bash
# 确保后端已在另一个终端运行，然后：
streamlit run frontend/app.py
```

浏览器自动打开 http://localhost:8501

- [ ] **Step 4: 手动验证演示路径**

按以下顺序测试，确认每步符合预期：

1. 输入 `"今天天气真好"` → 应判定**正常**
2. 输入 `"加我威信领红包"` → 应判定**违规（诈骗引流）**，召回相似案例
3. 输入 `"独家消息未经证实快转发"` → 应判定**违规（虚假信息）**
4. 在侧边栏添加新样本 `"私我免费送礼"` 类别`诈骗引流` → 再输入 `"私信我免费获取"`，应召回该新样本

- [ ] **Step 5: 提交**

```bash
git add frontend/app.py
git commit -m "feat: add Streamlit UI with workflow trace, vector results, and verdict display"
```

---

## Task 10: 最终整合验证

**Files:**（无新文件）

- [ ] **Step 1: 运行完整测试套件**

```bash
pytest -v --tb=short
```

预期：所有测试 PASSED

- [ ] **Step 2: 一键启动脚本验证**

分别在两个终端运行：

**终端 1（后端）：**
```bash
cd FilterDemo
cp .env.example .env
# 编辑 .env，填入真实 API Key
uvicorn backend.main:app --reload --port 8000
```

**终端 2（前端）：**
```bash
cd FilterDemo
streamlit run frontend/app.py
```

- [ ] **Step 3: 最终提交**

```bash
git add .
git commit -m "chore: finalize content moderation demo - all tests passing, UI verified"
```

---

## 面试演示口径参考

| 面试官问题 | 回答要点 |
|-----------|---------|
| 为什么用 RAG？ | 纯 LLM 判断不稳定；向量检索先召回已知违规案例作 few-shot，让 LLM 有参考依据，精准度更高 |
| LangGraph 的作用？ | 将审核逻辑拆成有状态的 DAG，每节点职责单一，便于监控、调试、替换单节点逻辑，对应生产中的 Workflow 管理 |
| Prompt 策略？ | 角色设定 + 规则说明 + 动态 few-shot + 强制 JSON 格式输出，避免 LLM 返回格式不稳定 |
| 如何迭代优化？ | 收集误判案例加入向量库；调整 Prompt 规则；可接入人工复核队列形成闭环 |
| 如何量化效果？ | 准确率/召回率/误报率；平均审核耗时；人工复核量下降比例 |
