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
