# Enterprise Knowledge Multi-Agent QA

企业知识库多 Agent 问答示例项目，基于 FastAPI、LangGraph、Milvus Lite 和 OpenAI-compatible API 构建 RAG 工作流。

## 功能特性

- Ingest Agent: 文档解析、切片、向量化入库
- Retrieve Agent: Milvus Lite 向量检索 + BM25 关键词召回
- Answer Agent: 基于检索上下文生成回答
- Critic Agent: 对回答质量进行检查并补充建议
- Simple Frontend: 轻量级 HTML 前端页面，用于本地演示

## 演示截图

![前端上传与问答界面](docs/screenshots/frontend-upload.png)

前端页面提供：

- 批量上传 `.txt`、`.pdf`、`.docx`、`.xlsx` 知识库文件
- 角色和部门选择，用于演示简单的 ACL 检索过滤
- 问答结果展示，包括答案、来源、质量检查和执行轨迹

## 项目结构

```text
.
├── app/              # FastAPI 应用和多 Agent RAG 工作流
├── data/             # 本地知识库文件目录，默认不提交到 Git
├── docs/             # 截图和文档资源
├── frontend/         # 静态前端演示页面
├── scripts/          # 工具脚本
├── .env.example      # 环境变量示例
├── requirements.txt  # Python 依赖
└── README.md
```

## 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

编辑 `.env`，至少配置以下变量：

- `LLM_API_KEY`
- `LLM_BASE_URL`
- `CHAT_MODEL`
- `EMBEDDING_MODEL`
- `VECTOR_DIM`

`VECTOR_DIM` 必须与 embedding 模型输出向量维度一致。

## 构建知识库索引

把知识库文件放到 `data/` 目录。支持格式：

- `.txt`
- `.pdf`
- `.docx`
- `.xlsx`

然后构建本地 Milvus Lite 索引：

```bash
python3 scripts/ingest.py
```

该命令会生成 `data/milvus_lite.db`、`data/index.json`、`data/audit.log` 等本地运行文件。除了 `data/README.md`，整个 `data/` 目录默认都会被 Git 忽略，因此知识库文件和生成的索引只保留在本地。

## 启动后端

```bash
uvicorn app.main:app --reload --port 8000
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

调用问答接口：

```bash
curl -X POST http://127.0.0.1:8000/qa \
  -H "Content-Type: application/json" \
  -d '{"question":"公司请假制度是什么？"}'
```

## 启动前端

```bash
cd frontend
python3 -m http.server 5500
```

浏览器打开：

```text
http://127.0.0.1:5500
```

前端默认调用 `http://127.0.0.1:8000`，因此需要先启动后端服务。

## 使用流程

1. 配置 `.env`。
2. 启动后端服务。
3. 打开前端页面。
4. 上传本地知识库文件。
5. 在前端重建索引，或运行 `python3 scripts/ingest.py`。
6. 提问并查看答案来源。
