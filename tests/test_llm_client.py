# tests/test_llm_client.py
import os
from unittest.mock import patch, MagicMock


def _make_mock_response(content: str):
    mock_response = MagicMock()
    mock_response.choices[0].message.content = content
    mock_response.usage.prompt_tokens = 10
    mock_response.usage.completion_tokens = 5
    mock_response.usage.total_tokens = 15
    return mock_response


def test_chat_complete_returns_dict(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    expected = {"content": "test response", "token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    with patch("backend.services.llm_client._call_openai_compatible", return_value=expected):
        from backend.services.llm_client import chat_complete
        result = chat_complete([{"role": "user", "content": "hello"}])

    assert isinstance(result, dict)
    assert result["content"] == "test response"
    assert result["token_usage"]["total_tokens"] == 15


def test_chat_complete_azure(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    expected = {"content": "azure response", "token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    with patch("backend.services.llm_client._call_openai_compatible", return_value=expected):
        from backend.services.llm_client import chat_complete
        result = chat_complete([{"role": "user", "content": "hello"}])

    assert isinstance(result, dict)
    assert result["content"] == "azure response"
    assert result["token_usage"]["prompt_tokens"] == 10
