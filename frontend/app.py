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
