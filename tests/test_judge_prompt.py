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
