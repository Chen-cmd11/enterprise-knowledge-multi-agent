from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.config import DATA_DIR
from app.graph.workflow import build_graph
from app.audit import write_audit
from app.ingest_service import rebuild_from_data_dir, SUPPORTED_EXTS

app = FastAPI(title="Enterprise Multi-Agent Knowledge QA")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

graph = build_graph()


class QARequest(BaseModel):
    question: str
    user_id: str = "u_demo"
    role: str = "employee"
    dept: str = "general"
    detail: bool = False


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/qa")
def qa(req: QARequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")

    init_state = {
        "question": req.question,
        "user_id": req.user_id,
        "role": req.role,
        "dept": req.dept,
        "detail": req.detail,
        "contexts": [],
        "trace": [],
    }
    out = graph.invoke(init_state)

    contexts = out.get("contexts", [])[:8]
    result = {
        "question": req.question,
        "answer": out.get("final_answer", ""),
        "review": out.get("review", ""),
        "sources": [
            {
                "source": c.get("source", "unknown"),
                "score": round(float(c.get("score", 0.0)), 4),
                "vector_score": round(float(c.get("vector_score", 0.0)), 4),
                "bm25_score": round(float(c.get("bm25_score", 0.0)), 4),
                "acl_roles": c.get("acl_roles", "*"),
                "acl_depts": c.get("acl_depts", "*"),
            }
            for c in contexts
        ],
        "trace": out.get("trace", []),
    }

    write_audit(
        {
            "user_id": req.user_id,
            "role": req.role,
            "dept": req.dept,
            "detail": req.detail,
            "question": req.question,
            "rejected": "拒答" in result["answer"],
            "source_count": len(result["sources"]),
            "sources": [s["source"] for s in result["sources"]],
        }
    )

    return result


@app.post("/kb/upload-batch")
async def upload_batch(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="no files uploaded")

    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    skipped = []
    for f in files:
        name = Path(f.filename or "").name
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXTS:
            skipped.append({"file": name, "reason": f"unsupported: {ext}"})
            continue
        target = data_dir / name
        content = await f.read()
        target.write_bytes(content)
        saved.append(name)

    if not saved:
        return {"saved": saved, "skipped": skipped, "indexed": None}

    indexed = rebuild_from_data_dir()
    return {"saved": saved, "skipped": skipped, "indexed": indexed}
