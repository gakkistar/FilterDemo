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
