# Enterprise Knowledge Multi-Agent QA

企业知识库多 Agent 问答示例项目，基于 FastAPI、LangGraph、Milvus Lite 和 OpenAI-compatible API 构建 RAG 工作流。

## Features

- Ingest Agent: 文档解析、切片、向量化入库
- Retrieve Agent: Milvus Lite 向量检索 + BM25 关键词召回
- Answer Agent: 基于检索上下文生成回答
- Critic Agent: 对回答质量进行检查并补充建议
- Simple Frontend: 轻量 HTML 页面用于本地演示

## Demo

![Frontend upload and QA interface](docs/screenshots/frontend-upload.png)

The frontend provides:

- Batch upload for `.txt`, `.pdf`, `.docx`, and `.xlsx` knowledge-base files
- Role and department selectors for simple ACL-style retrieval filtering
- Question answering with answer, sources, review, and trace panels

## Project Structure

```text
.
├── app/              # FastAPI app and multi-agent RAG workflow
├── data/             # Local knowledge-base files ignored by Git
├── docs/             # Optional screenshots and documentation assets
├── frontend/         # Static frontend demo
├── scripts/          # Utility scripts
├── .env.example      # Example environment variables
├── requirements.txt  # Python dependencies
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and configure at least:

- `LLM_API_KEY`
- `LLM_BASE_URL`
- `CHAT_MODEL`
- `EMBEDDING_MODEL`
- `VECTOR_DIM`

`VECTOR_DIM` must match the embedding model output dimension.

## Build The Knowledge Index

Put knowledge files in `data/`. Supported formats:

- `.txt`
- `.pdf`
- `.docx`
- `.xlsx`

Then build the local Milvus Lite index:

```bash
python3 scripts/ingest.py
```

This generates local runtime files such as `data/milvus_lite.db`, `data/index.json`, and `data/audit.log`. The whole `data/` directory is ignored by Git except for `data/README.md`, so knowledge-base files and generated indexes stay local.

## Run Backend

```bash
uvicorn app.main:app --reload --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/qa \
  -H "Content-Type: application/json" \
  -d '{"question":"公司请假制度是什么？"}'
```

## Run Frontend

```bash
cd frontend
python3 -m http.server 5500
```

Open:

```text
http://127.0.0.1:5500
```

The backend must be running at `http://127.0.0.1:8000`.

## Typical Workflow

1. Configure `.env`.
2. Start the backend.
3. Open the frontend.
4. Upload local knowledge-base files.
5. Rebuild the index from the frontend or run `python3 scripts/ingest.py`.
6. Ask questions and review sources.

## Notes For GitHub Publishing

- Do not commit `.env`; commit `.env.example` only.
- Do not commit `.venv`, `__pycache__`, local Milvus databases, generated indexes, or logs.
- Knowledge-base files in `data/` are ignored by default.
- The repository keeps only `data/README.md` so the directory purpose is clear.

## Publish To GitHub

Create an empty GitHub repository, then run:

```bash
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/enterprise-knowledge-multi-agent.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.
