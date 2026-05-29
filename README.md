# 🛡️ 内容安全审核 Demo

基于 **RAG + LangGraph Workflow** 的内容安全审核系统，用于检测用户昵称和发言中的违规内容。

## 技术架构

```
用户输入
   ↓
① 预处理节点       — 清洗、截断
   ↓
② 向量检索节点     — ChromaDB 召回 Top-3 相似违规案例
   ↓
③ LLM 研判节点     — Few-shot Prompt + JSON 结构化输出
   ↓
④ 输出汇总节点     — 汇总 Workflow Trace + Token 消耗
```

**Tech Stack**

| 层级 | 技术 |
|------|------|
| Workflow 引擎 | LangGraph (StateGraph) |
| 向量数据库 | ChromaDB (本地持久化) |
| 嵌入模型 | sentence-transformers `paraphrase-multilingual-MiniLM-L12-v2`（本地离线） |
| LLM | DeepSeek / Azure OpenAI（`.env` 切换） |
| 后端 API | FastAPI |
| 前端 | Streamlit |

## 功能特性

- 🔍 **双阶段审核**：向量相似度检索 + LLM 语义理解，减少漏判
- ⚡ **Workflow 追踪**：每个节点执行时间、详情实时展示
- 🪙 **Token 消耗统计**：Prompt / Completion / Total 全链路可观测
- 📚 **样本库管理**：在线添加违规样本、查看全部样本（按类别分组）
- 🔄 **LLM 可切换**：支持 DeepSeek 和 Azure OpenAI，`.env` 一行切换
- 🛡️ **容错设计**：JSON 解析三层降级，解析失败默认"正常"避免误伤

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 首次运行会自动下载嵌入模型（约 470MB），之后本地缓存无需重复下载。

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填入配置：

```bash
cp .env.example .env
```

```env
# 选择 LLM：deepseek 或 azure_openai
LLM_PROVIDER=azure_openai

# DeepSeek
DEEPSEEK_API_KEY=your_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# Azure OpenAI
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-5.4-mini
AZURE_OPENAI_API_VERSION=2025-04-01
```

### 3. 一键启动

```powershell
.\start.ps1
```

脚本会自动启动后端（等待就绪）再启动前端：

- 后端 API：http://localhost:8000
- 前端界面：http://localhost:8501
- API 文档：http://localhost:8000/docs

## 项目结构

```
FilterDemo/
├── backend/
│   ├── main.py                  # FastAPI 入口（/moderate, /cases, /health）
│   ├── data/seed_cases.json     # 初始违规样本（8条）
│   ├── services/
│   │   ├── llm_client.py        # LLM 统一接口（DeepSeek / Azure OpenAI）
│   │   └── vector_store.py      # ChromaDB CRUD + 相似度检索
│   ├── prompts/
│   │   └── judge_prompt.py      # 4层 Prompt（角色+规则+Few-shot+JSON格式）
│   └── workflow/
│       ├── nodes.py             # LangGraph 4个节点函数
│       └── graph.py             # StateGraph 编译
├── frontend/
│   └── app.py                   # Streamlit UI
├── tests/                       # 24个单元测试（全部通过）
├── chroma_db/                   # 本地向量数据库（自动生成，不上传）
├── start.ps1                    # 一键启动脚本
└── .env.example                 # 环境变量模板
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/moderate` | 审核内容，返回 Workflow 全链路结果 |
| `GET` | `/health` | 系统状态（LLM 提供商、样本数量） |
| `POST` | `/cases` | 添加违规样本到向量库 |
| `GET` | `/cases` | 获取所有样本 |
| `GET` | `/cases/search?q=关键词` | 向量相似度检索 |

## 违规类别

| 类别 | 示例 |
|------|------|
| 诈骗引流 | "加我威信领红包"、"私信我有内部消息" |
| 虚假信息 | "独家爆料未经证实"、"震惊真相被隐瞒了" |

## 运行测试

```bash
python -m pytest tests/ -v
```

24 个测试全部通过，覆盖：LLM 客户端、向量存储、Prompt 构建、节点逻辑、API 端点、端到端图执行。

## 向量数据存储

向量数据持久化在本地 `chroma_db/` 目录：

- `chroma.sqlite3` — 文本内容 + 元数据（可用 [DB Browser for SQLite](https://sqlitebrowser.org/) 直接查看）
- `<uuid>/` — HNSW 向量索引（二进制）
