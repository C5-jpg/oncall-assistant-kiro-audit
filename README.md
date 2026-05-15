# On-Call SOP Assistant (Kiro Audit Fix Edition)

> **工业级 On-Call 值班助手** | Python 3.10+ · Qwen3-Embedding-8B 向量检索 · GLM-4.6 LLM Agent · Vercel 部署

基于公司内部 SOP 文档的智能值班助手 Web 应用。支持关键词搜索、语义搜索、AI Agent 对话三种模式，覆盖 `/v1`、`/v2`、`/v3` 三个阶段。

**在线体验：** https://question-1kiroaudit-86kcmirtv-jakes-projects-32f0fb70.vercel.app

---

## 效果展示

### Phase 1 — 关键词搜索 (`/v1`)

输入 `OOM`，返回 `sop-001`（后端服务）排第一，附带 snippet 和相关性分数。点击标题可打开完整 SOP 文档。

### Phase 2 — 语义搜索 (`/v2`)

输入 `服务器挂了`（文档中不含这四个字的连续出现），语义扩展后返回 `sop-001`（后端服务）和 `sop-004`（SRE 基础设施）。

### Phase 3 — AI Agent 对话 (`/v3`)

输入 `P0 故障的响应流程是什么？`，Agent 综合读取 4 份 SOP（后端、SRE、安全、网络），给出跨团队的 P0 响应流程。界面展示工具调用轨迹和 LLM 推理状态。

---

## 架构总览

```
┌─────────────────────────────────────────────────────────────────┐
│                    HTTP Server (ThreadingHTTPServer)             │
│                                                                  │
│   GET /v1 ──► 搜索页面        GET /v1/search?q= ──► 关键词搜索  │
│   GET /v2 ──► 搜索页面        GET /v2/search?q= ──► 语义搜索    │
│   GET /v3 ──► 聊天页面        POST /v3/chat ──► Agent 对话      │
│   GET /doc/{id} ──► SOP 文档  GET /logo.svg ──► Kimi Logo       │
└────────────────────────────┬────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
     ┌────────▼─────────┐         ┌─────────▼──────────┐
     │  OnCallService   │         │    OnCallAgent     │
     │                  │         │   (LLM + fallback) │
     │  HybridSearch    │         │   readFile tool    │
     │  KeywordIndex    │         │   MemoryStore      │
     │  VectorIndex     │         │                    │
     └────────┬─────────┘         └─────────┬──────────┘
              │                             │
     ┌────────▼─────────┐         ┌─────────▼──────────┐
     │  EmbeddingClient │         │    LLMClient       │
     │  Qwen3-Embedding │         │    GLM-4.6         │
     │  (SiliconFlow)   │         │    (Zhipu)         │
     └──────────────────┘         └────────────────────┘
```

**数据流：** HTML 文件 → `chunker` 分块 → `KeywordIndex` + `VectorIndex` 索引 → `HybridSearch` 混合检索 → `OnCallAgent` 读取 SOP 并生成回答 → JSON HTTP 响应 → 前端渲染

---

## 快速运行

**环境要求：** Python 3.10+

### 1. 安装依赖

```bash
cd code
pip install -r requirements.txt
```

### 2. 配置 API 密钥（可选）

```bash
cp .env.example .env
# 编辑 .env 填入真实 API 密钥
```

- **嵌入 API：** SiliconFlow Qwen3-Embedding-8B（用于语义搜索）
- **LLM API：** Zhipu GLM-4.6（用于 Agent 对话）

不配置密钥时自动降级到离线模式（关键词搜索 + 确定性 Agent）。

### 3. 启动服务

```bash
# HTTP API + Gradio UI
python main.py serve

# 仅 HTTP API
python main.py http

# 内置自测
python main.py self-test
```

### 4. 打开页面

| 阶段 | URL | 说明 |
|------|-----|------|
| Phase 1 | http://127.0.0.1:8000/v1 | 关键词搜索 |
| Phase 2 | http://127.0.0.1:8000/v2 | 语义搜索 |
| Phase 3 | http://127.0.0.1:8000/v3 | Agent 对话 |

---

## API 文档

### `GET /health` — 健康检查

```json
{
  "status": "ok",
  "documents": 10,
  "chunks": 104,
  "embedding_api": true,
  "llm_api": true
}
```

### `POST /v1/documents` — 导入文档

```json
{ "id": "sop-custom", "html": "<html>...</html>" }
→ 201 { "id": "sop-custom", "title": "..." }
```

### `GET /v1/search?q=` — 关键词搜索

### `GET /v2/search?q=` — 语义搜索

### `POST /v3/chat` — Agent 对话

```json
{ "message": "数据库主从延迟超过30秒怎么处理？", "session_id": "optional" }
→ { "answer": "...", "tool_calls": [...], "sources": [...], "used_llm": true }
```

### `GET /doc/{id}` — 查看 SOP 文档

返回指定 SOP 的完整 HTML，支持 `/doc/sop-001` 和 `/doc/sop-001.html` 两种格式。

---

## 项目结构

```
code/
├── main.py                    # CLI 入口（serve/http/ui/self-test）
├── requirements.txt           # Python 依赖
├── oncall/                    # 核心包
│   ├── __init__.py            # 版本号
│   ├── agent.py               # LLM Agent + 确定性 fallback
│   ├── chunker.py             # HTML 分块器
│   ├── config.py              # 配置管理（.env + 环境变量）
│   ├── domain_rules.py        # 领域语义规则
│   ├── embedding.py           # Qwen3-Embedding-8B 客户端
│   ├── gradio_app.py          # Gradio UI
│   ├── html_parser.py         # HTML 可见文本提取
│   ├── http_server.py         # HTTP API 服务器
│   ├── hybrid_search.py       # 混合搜索（关键词 + 向量）
│   ├── keyword_index.py       # BM25 关键词索引
│   ├── llm.py                 # GLM-4.6 LLM 客户端
│   ├── memory.py              # 会话记忆存储
│   ├── service.py             # 服务层（OnCallService）
│   ├── tokenizer.py           # 中文 n-gram 分词
│   ├── tools.py               # readFile 工具
│   └── vector_index.py        # 向量索引
├── tests/                     # 测试
├── smoke_http.py              # HTTP 冒烟测试
└── run_selftest_to_file.py    # 自测输出到文件
data/                          # 10 份 SOP HTML 文档
kimi-with-icon-light.svg       # Kimi Logo
.env.example                   # 环境变量模板
.gitignore                     # Git 忽略规则
```

---

## 测试数据

| 文件 | 部门 | 关键内容 | 特殊设计 |
|------|------|----------|----------|
| `sop-001.html` | 后端服务 | OOM、服务超时、降级策略 | 标准 HTML |
| `sop-002.html` | 数据库 DBA | 主从延迟、慢查询 | `<script>` 含干扰词 |
| `sop-003.html` | 前端 Web | 页面白屏、CDN | 大量 HTML 实体 |
| `sop-004.html` | SRE | K8s、Etcd、Ingress | HTML 标签未闭合 |
| `sop-005.html` | 信息安全 | DDoS、SQL 注入 | 极深嵌套 div |
| `sop-006.html` | 数据平台 | ETL、Flink、HDFS | 末尾 script |
| `sop-007.html` | 移动端 | 崩溃率、热修复 | 标准 HTML |
| `sop-008.html` | AI 算法 | 模型推理、质量下降 | 头尾 script |
| `sop-009.html` | QA | 自动化测试 | 含完整 CSS |
| `sop-010.html` | 网络 CDN | CDN 故障、DNS | 大量 HTML 实体 |

---

## 部署到 Vercel

### 自动部署（推荐）

```bash
cd question-1_kiro_audit_fix
vercel --prod --yes --token="your-vercel-token"
```

### 环境变量设置

在 Vercel 项目设置中添加：
- `EMBEDDING_API_KEY` — SiliconFlow API 密钥
- `LLM_API_KEY` — Zhipu GLM API 密钥

不设置时自动降级到离线模式。

### 部署配置

- `vercel.json` — 路由配置 + 60s 超时
- `api/index.py` — Serverless 入口
- `api/requirements.txt` — Vercel 专用依赖（排除 gradio）

---

## 技术亮点

1. **混合检索** — BM25 关键词 + Qwen3-Embedding-8B 向量 + RRF 融合排序
2. **LLM Agent** — GLM-4.6 驱动的多步工具调用 Agent，支持对话历史
3. **确定性 Fallback** — 无 API 密钥时自动降级，保证考试验证通过
4. **中文 n-gram 分词** — 不依赖 jieba，使用 2/3/4-gram 实现中文子串匹配
5. **会话记忆** — 短期消息历史 + 中期事实提取，支持多用户并发
6. **安全 readFile** — 路径遍历防护，禁止通配符和路径分隔符
7. **Serverless 适配** — CACHE_DIR 重定向到 /tmp，兼容 Vercel 只读文件系统

---

## 许可证

本项目为编程面试作品，仅供学习参考。
