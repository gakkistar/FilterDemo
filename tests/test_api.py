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
    mock_llm = {"content": '{"verdict":"违规","reason":"含引流内容","confidence":0.95,"category":"诈骗引流"}',
                "token_usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}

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
    mock_llm = {"content": '{"verdict":"正常","reason":"空内容","confidence":0.0,"category":"正常"}',
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    with patch("backend.workflow.nodes.search_similar", return_value=[]), \
         patch("backend.workflow.nodes.chat_complete", return_value=mock_llm), \
         patch("backend.main._seed_if_needed"):
        from backend.main import app
        client = TestClient(app)
        response = client.post("/moderate", json={"text": "   ", "content_type": "comment"})
    assert response.status_code == 200
    assert response.json()["error"] == "输入内容不能为空"
