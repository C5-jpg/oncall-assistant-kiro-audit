# 如何给公开仓库添加密钥实现私人仓库的效果

> 本指南说明如何将公开仓库 `oncall-assistant-kiro-audit` 配置为具有完整 API 功能的私有部署，而无需将密钥提交到 Git 仓库。

---

## 背景

公开仓库 `https://github.com/C5-jpg/oncall-assistant-kiro-audit` 不包含任何 API 密钥。克隆后默认运行在**离线模式**：

- Phase 1 关键词搜索：正常工作
- Phase 2 语义搜索：降级为关键词搜索（无向量检索）
- Phase 3 Agent 对话：降级为确定性回答（无 LLM 推理）

要启用完整功能，需要配置两个 API 密钥：

| 密钥 | 用途 | 提供商 |
|------|------|--------|
| `EMBEDDING_API_KEY` | 向量嵌入（语义搜索） | SiliconFlow |
| `LLM_API_KEY` | LLM 推理（Agent 对话） | Zhipu 智谱 |

---

## 方法一：本地 `.env` 文件（推荐）

### 步骤

1. **克隆公开仓库**

```bash
git clone https://github.com/C5-jpg/oncall-assistant-kiro-audit.git
cd oncall-assistant-kiro-audit
```

2. **复制环境变量模板**

```bash
cp .env.example .env
```

3. **编辑 `.env` 填入真实密钥**

```env
# 嵌入 API (SiliconFlow)
EMBEDDING_API_BASE=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=sk-你的siliconflow密钥
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
EMBEDDING_DIM=1024

# LLM API (Zhipu 智谱)
LLM_API_BASE=https://open.bigmodel.cn/api/coding/paas/v4
LLM_API_KEY=你的智谱密钥
LLM_MODEL=glm-4.6
```

4. **验证 `.env` 不会被提交**

```bash
git status
# .env 不应该出现在变更列表中（已被 .gitignore 排除）
```

5. **启动服务**

```bash
cd code
pip install -r requirements.txt
python main.py serve
```

### 原理

- `.gitignore` 包含 `.env` 规则，确保密钥不会被提交到 Git
- `.env.example` 是模板文件，不含真实密钥，可以安全提交
- `config.py` 使用 `python-dotenv` 自动加载 `.env` 文件

---

## 方法二：Vercel 环境变量（部署用）

### 步骤

1. **Fork 或直接使用公开仓库**

2. **在 Vercel 项目设置中添加环境变量**

   - 进入 Vercel 项目 → Settings → Environment Variables
   - 添加以下变量：

   | Key | Value |
   |-----|-------|
   | `EMBEDDING_API_KEY` | `sk-你的siliconflow密钥` |
   | `LLM_API_KEY` | `你的智谱密钥` |

3. **重新部署**

```bash
vercel --prod --yes
```

### 原理

- Vercel 环境变量在运行时注入，不会出现在代码中
- 优先级：环境变量 > `.env` 文件 > 默认值
- `config.py` 使用 `os.environ.get()` 读取环境变量

---

## 方法三：GitHub Secrets + CI/CD（团队用）

### 步骤

1. **在 GitHub 仓库中添加 Secrets**

   - 进入仓库 → Settings → Secrets and variables → Actions
   - 添加以下 secrets：

   | Name | Value |
   |------|-------|
   | `EMBEDDING_API_KEY` | `sk-你的siliconflow密钥` |
   | `LLM_API_KEY` | `你的智谱密钥` |

2. **创建 GitHub Actions 工作流**

```yaml
# .github/workflows/deploy.yml
name: Deploy to Vercel
on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: amondnet/vercel-action@v25
        with:
          vercel-token: ${{ secrets.VERCEL_TOKEN }}
          vercel-org-id: ${{ secrets.VERCEL_ORG_ID }}
          vercel-project-id: ${{ secrets.VERCEL_PROJECT_ID }}
          vercel-args: '--prod'
        env:
          EMBEDDING_API_KEY: ${{ secrets.EMBEDDING_API_KEY }}
          LLM_API_KEY: ${{ secrets.LLM_API_KEY }}
```

### 原理

- GitHub Secrets 加密存储，即使仓库是公开的也无法查看
- CI/CD 流程在构建时注入环境变量
- 适合团队协作场景

---

## 安全注意事项

### 绝对不要做的事

- **不要**将 `.env` 文件提交到 Git 仓库
- **不要**在代码中硬编码 API 密钥
- **不要**在公开的 Issue 或 PR 中粘贴密钥
- **不要**将私有仓库的 `.env` 文件复制到公开仓库

### 最佳实践

- **定期轮换密钥**：每 3-6 个月更换一次 API 密钥
- **使用最小权限**：API 密钥只授予必要的权限
- **监控使用量**：定期检查 API 调用量，防止密钥泄露后被滥用
- **使用环境变量**：生产环境优先使用环境变量而非 `.env` 文件

### 如果密钥泄露了

1. **立即撤销泄露的密钥**：在 API 提供商的控制台撤销
2. **生成新密钥**：创建新的 API 密钥
3. **清理 Git 历史**：使用 `git filter-branch` 或 `BFG Repo-Cleaner` 从历史中移除
4. **更新所有部署**：更新 Vercel 环境变量、本地 `.env` 等

---

## 两种仓库的对比

| 特性 | 公开仓库 + `.env` | 私有仓库 |
|------|-------------------|----------|
| 代码可见性 | 公开 | 私有 |
| 密钥安全性 | 高（本地 `.env` 不提交） | 高（仓库私有） |
| 协作便利性 | 高（Fork + 自己配置） | 低（需要仓库权限） |
| 面试提交 | 适合 | 不适合 |
| 生产部署 | 适合（配合 Vercel 环境变量） | 适合 |

**推荐方案：** 公开仓库 + 本地 `.env` 文件。这样既能展示代码，又能保护密钥。

---

## 快速验证清单

- [ ] `.env` 文件存在且包含真实密钥
- [ ] `.env` 在 `.gitignore` 中
- [ ] `git status` 不显示 `.env` 文件
- [ ] `python main.py self-test` 通过
- [ ] `http://127.0.0.1:8000/v2/search?q=服务器挂了` 返回语义搜索结果
- [ ] `http://127.0.0.1:8000/v3` Agent 对话使用 LLM 推理
