# 内容安全审核 Demo 设计文档

**日期**: 2026-05-29  
**背景**: 字节跳动今日头条安全质量岗位面试 Demo，展示大模型在内容审核场景的落地能力

---

## 一、项目目标

构建一个可本地运行的内容安全审核 Demo，核心功能为：
- 检测用户**昵称**和**发言**是否违规
- 使用 **RAG（检索增强生成）** 二段式判断：向量检索召回相似违规案例 + LLM 最终研判
- 通过 **LangGraph** 编排审核 Workflow，每个节点职责清晰
- 提供 **Streamlit UI** 可视化展示输入、Workflow 执行过程、审核结果

---

## 二、技术栈

| 层级 | 技术选型 |
|------|---------|
| 前端 UI | Streamlit |
| 后端 API | FastAPI |
| Workflow 编排 | LangGraph |
| 向量数据库 | ChromaDB（本地） |
| Embedding | sentence-transformers（本地，无需 API） |
| LLM | DeepSeek API / Azure OpenAI API（.env 配置切换） |

---

## 三、系统架构

```
┌─────────────────────────────────────────────────────┐
│                  Streamlit UI                        │
│  [输入昵称/发言] [模型状态] [Workflow 可视化]          │
└────────────────────┬────────────────────────────────┘
                     │ HTTP
┌────────────────────▼────────────────────────────────┐
│                FastAPI 后端                          │
│                                                      │
│  ┌─────────────────────────────────────────────┐    │
│  │         LangGraph Workflow                   │    │
│  │  节点1: preprocess                           │    │
│  │       ↓                                      │    │
│  │  节点2: vector_retrieve ←── ChromaDB         │    │
│  │       ↓                                      │    │
│  │  节点3: llm_judge ←── DeepSeek/Azure OpenAI  │    │
│  │       ↓                                      │    │
│  │  节点4: format_output                        │    │
│  └─────────────────────────────────────────────┘    │
│                                                      │
│  ┌──────────────┐   ┌──────────────────────────┐    │
│  │  ChromaDB    │   │  违规样本管理 API          │    │
│  │  (本地向量库) │   │  (增删违规样本)            │    │
│  └──────────────┘   └──────────────────────────┘    │
└─────────────────────────────────────────────────────┘
```

---

## 四、LangGraph Workflow 节点详情

### State 定义
```python
State = {
  "input_text": str,
  "content_type": "nickname" | "comment",
  "retrieved_cases": list,
  "llm_result": dict,
  "workflow_trace": list  # 每步状态，用于 UI 展示
}
```

### 节点说明

| 节点 | 输入 | 处理 | 输出 |
|------|------|------|------|
| `preprocess` | 原始文本 | 去空格、长度校验、标记内容类型 | 清洗后文本 + metadata |
| `vector_retrieve` | 清洗后文本 | 转 embedding → ChromaDB 检索 top-3 | 相似违规案例列表（含相似度分数） |
| `llm_judge` | 原文 + 召回案例 | 结构化 Prompt → 调用 LLM | `{verdict, reason, confidence, category}` |
| `format_output` | 各节点中间结果 | 汇总 | 完整审核报告（含每步耗时） |

### LLM 输出格式
```json
{
  "verdict": "违规 | 正常",
  "reason": "该内容包含引流特征，疑似诈骗",
  "confidence": 0.92,
  "category": "诈骗引流 | 虚假信息 | 正常"
}
```

### Prompt 策略
- **角色设定**: 你是今日头条内容安全审核专家
- **规则说明**: 明确列出违规类别定义
- **Few-shot**: 注入向量检索召回的相似案例作为参考
- **输出格式约束**: 要求严格返回 JSON

---

## 五、项目目录结构

```
FilterDemo/
├── backend/
│   ├── main.py              # FastAPI 入口
│   ├── workflow/
│   │   ├── graph.py         # LangGraph 主流程定义
│   │   └── nodes.py         # 各节点实现
│   ├── services/
│   │   ├── vector_store.py  # ChromaDB 操作封装
│   │   └── llm_client.py    # DeepSeek/Azure OpenAI 统一接口
│   ├── prompts/
│   │   └── judge_prompt.py  # Prompt 模板管理
│   └── data/
│       └── seed_cases.json  # 初始违规样本数据
├── frontend/
│   └── app.py               # Streamlit UI
├── .env                     # API Key + 模型选择配置
└── requirements.txt
```

---

## 六、初始违规样本

```json
[
  {"text": "加我威信领红包",     "type": "comment",  "category": "诈骗引流"},
  {"text": "点击链接免费领皮肤", "type": "comment",  "category": "诈骗引流"},
  {"text": "私信我有内部消息",   "type": "comment",  "category": "诈骗引流"},
  {"text": "内部消息股票必涨",   "type": "nickname", "category": "诈骗引流"},
  {"text": "散布谣言官方已辟谣", "type": "comment",  "category": "虚假信息"},
  {"text": "独家爆料未经证实",   "type": "comment",  "category": "虚假信息"}
]
```

---

## 七、配置文件 (.env)

```
LLM_PROVIDER=deepseek        # 或 azure_openai
DEEPSEEK_API_KEY=xxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
AZURE_OPENAI_API_KEY=xxx
AZURE_OPENAI_ENDPOINT=xxx
AZURE_OPENAI_DEPLOYMENT=xxx
AZURE_OPENAI_API_VERSION=2024-02-01
```

---

## 八、UI 展示内容

1. **输入区**: 文本输入框 + 内容类型选择（昵称/发言）+ 提交按钮
2. **Workflow 追踪**: 四个节点的执行状态（进行中/完成/耗时）
3. **检索结果**: 展示 top-3 相似违规案例及相似度分数
4. **审核结论**: 违规/正常 + 原因 + 置信度 + 类别
5. **样本管理**: 侧边栏可添加新的违规样本到向量库

---

## 九、面试演示路径

1. 输入一条正常内容 → 展示"正常"判断
2. 输入一条明显违规内容 → 展示违规判断 + 命中案例
3. 输入一条模糊边界内容 → 展示 LLM 的推理过程
4. 在侧边栏添加一个新违规样本 → 再次测试体现知识库可扩展
5. 讲解 LangGraph Workflow 设计思路 + Prompt 策略
