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
