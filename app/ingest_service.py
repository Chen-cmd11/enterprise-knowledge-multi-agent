from pathlib import Path
from typing import List, Dict
import re

from app.config import EMBEDDING_MODEL, DATA_DIR
from app.llm_client import get_client
from app.vector_store import recreate_collection, insert_chunks
from app.doc_parsers import parse_file

client = get_client()

_SENT_END = re.compile(r'(?<=[。！？；\.!\?])\s*')
_PARA_SEP = re.compile(r'\n{2,}|\n(?=\s*(?:[一二三四五六七八九十]|[0-9]+)[\.、\s])')
SUPPORTED_EXTS = {".txt", ".pdf", ".docx", ".xlsx"}


def chunk_text(text: str, max_size: int = 500, overlap: int = 80) -> List[str]:
    paragraphs = [p.strip() for p in _PARA_SEP.split(text) if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    chunks: List[str] = []
    buf = ""

    def flush(current: str) -> str:
        if current:
            chunks.append(current)
        return ""

    for para in paragraphs:
        candidate = (buf + "\n\n" + para).strip() if buf else para
        if len(candidate) <= max_size:
            buf = candidate
            continue

        buf = flush(buf)
        if len(para) <= max_size:
            buf = para
            continue

        for sent in _SENT_END.split(para):
            sent = sent.strip()
            if not sent:
                continue
            candidate = (buf + sent).strip() if buf else sent
            if len(candidate) <= max_size:
                buf = candidate
            else:
                buf = flush(buf)
                if len(sent) <= max_size:
                    buf = sent
                else:
                    start = 0
                    while start < len(sent):
                        end = min(len(sent), start + max_size)
                        chunks.append(sent[start:end])
                        if end == len(sent):
                            break
                        start = end - overlap
                    buf = ""

    flush(buf)
    return chunks


def embed_text(text: str):
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def acl_from_filename(name: str):
    roles = "*"
    depts = "*"
    parts = name.split("__")
    for p in parts[1:]:
        if p.startswith("roles="):
            roles = p.replace("roles=", "")
        elif p.startswith("depts="):
            depts = p.replace("depts=", "")
    return roles, depts


def rebuild_from_data_dir() -> Dict:
    data_path = Path(DATA_DIR)
    files = [f for f in data_path.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
    if not files:
        return {"indexed_files": 0, "indexed_chunks": 0, "details": []}

    recreate_collection()
    total_chunks = 0
    details = []

    for fp in files:
        content = parse_file(fp)
        chunks = chunk_text(content)
        rows = []
        roles, depts = acl_from_filename(fp.stem)
        for i, chunk in enumerate(chunks):
            rows.append(
                {
                    "source": fp.name,
                    "chunk_id": i,
                    "chunk": chunk,
                    "acl_roles": roles,
                    "acl_depts": depts,
                    "vector": embed_text(chunk),
                }
            )
        insert_chunks(rows)
        total_chunks += len(rows)
        details.append({"file": fp.name, "chunks": len(rows), "acl_roles": roles, "acl_depts": depts})

    return {"indexed_files": len(files), "indexed_chunks": total_chunks, "details": details}
