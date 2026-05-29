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
    usage = response.usage
    return {
        "content": response.choices[0].message.content,
        "token_usage": {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        },
    }


def chat_complete(messages: list[dict], temperature: float = 0.0) -> dict:
    """对外暴露的统一接口，返回 {content, token_usage}。"""
    return _call_openai_compatible(messages, temperature)
