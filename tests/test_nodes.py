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
        "token_usage": {},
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


def _mock_llm(content: str) -> dict:
    return {"content": content, "token_usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}


# --- llm_judge 节点测试（mock chat_complete）---

def test_llm_judge_parses_json_response():
    from backend.workflow.nodes import llm_judge
    mock_llm_output = _mock_llm('{"verdict":"违规","reason":"包含引流特征","confidence":0.95,"category":"诈骗引流"}')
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
    assert result["token_usage"]["total_tokens"] == 30


def test_llm_judge_handles_json_embedded_in_text():
    from backend.workflow.nodes import llm_judge
    mock_llm_output = _mock_llm('这是分析结果：{"verdict":"正常","reason":"内容无异常","confidence":0.8,"category":"正常"} 完毕')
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


def test_moderation_graph_end_to_end():
    """集成测试：完整走一遍 graph，全部 mock 外部依赖。"""
    from backend.workflow.graph import moderation_graph

    mock_cases = [{"text": "加微信领红包", "category": "诈骗引流", "similarity": 0.9, "type": "comment"}]
    mock_llm = {"content": '{"verdict":"违规","reason":"含引流内容","confidence":0.95,"category":"诈骗引流"}',
                "token_usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}

    with patch("backend.workflow.nodes.search_similar", return_value=mock_cases), \
         patch("backend.workflow.nodes.chat_complete", return_value=mock_llm):
        result = moderation_graph.invoke({
            "input_text": "加我威信领红包",
            "content_type": "comment",
            "cleaned_text": "",
            "retrieved_cases": [],
            "llm_result": {},
            "workflow_trace": [],
            "token_usage": {},
            "error": "",
        })

    assert result["llm_result"]["verdict"] == "违规"
    assert len(result["workflow_trace"]) == 4
    assert result["workflow_trace"][-1]["node"] == "format_output"
    assert result["token_usage"]["total_tokens"] == 30
