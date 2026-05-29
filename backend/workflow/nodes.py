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
