import json
from typing import List, Dict, Tuple
from app.config import EMBEDDING_MODEL, RECALL_K, VECTOR_WEIGHT, BM25_WEIGHT, RERANK_MODEL, TOP_K
from app.llm_client import get_client
from app.vector_store import search_chunks
from app.bm25_store import bm25_search
from app.security import is_allowed

client = get_client()


def embed_text(text: str) -> List[float]:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def _doc_key(item: Dict) -> Tuple[str, int]:
    return (item.get("source", ""), int(item.get("chunk_id", -1)))


def _safe_norm(value: float, v_min: float, v_max: float) -> float:
    if abs(v_max - v_min) < 1e-9:
        return 1.0
    return (value - v_min) / (v_max - v_min + 1e-9)


def _fuse_results(vec_hits: List[Dict], bm25_hits: List[Dict], recall_k: int) -> List[Dict]:
    merged: Dict[Tuple[str, int], Dict] = {}
    v_scores = [h.get("score", 0.0) for h in vec_hits] or [0.0]
    v_min, v_max = min(v_scores), max(v_scores)
    b_scores = [h.get("score", 0.0) for h in bm25_hits] or [0.0]
    b_min, b_max = min(b_scores), max(b_scores)

    for h in vec_hits:
        key = _doc_key(h)
        v = h.get("score", 0.0)
        v_norm = _safe_norm(v, v_min, v_max)
        merged[key] = {
            "source": h.get("source", "unknown"),
            "chunk_id": h.get("chunk_id", -1),
            "chunk": h.get("chunk", ""),
            "acl_roles": h.get("acl_roles", "*"),
            "acl_depts": h.get("acl_depts", "*"),
            "vector_score": float(v),
            "bm25_score": 0.0,
            "score": VECTOR_WEIGHT * v_norm,
        }

    for h in bm25_hits:
        key = _doc_key(h)
        b = h.get("score", 0.0)
        b_norm = _safe_norm(b, b_min, b_max)
        if key not in merged:
            merged[key] = {
                "source": h.get("source", "unknown"),
                "chunk_id": h.get("chunk_id", -1),
                "chunk": h.get("chunk", ""),
                "acl_roles": h.get("acl_roles", "*"),
                "acl_depts": h.get("acl_depts", "*"),
                "vector_score": 0.0,
                "bm25_score": float(b),
                "score": BM25_WEIGHT * b_norm,
            }
        else:
            merged[key]["bm25_score"] = float(b)
            merged[key]["score"] += BM25_WEIGHT * b_norm

    candidates = list(merged.values())
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:recall_k]


def _rerank_with_llm(question: str, candidates: List[Dict]) -> List[Dict]:
    if not RERANK_MODEL or not candidates:
        return candidates

    brief = [{"id": i, "source": c["source"], "chunk": c["chunk"][:500]} for i, c in enumerate(candidates)]
    prompt = (
        "请对候选知识片段按与问题的相关性进行重排，返回JSON数组，仅包含id，按从高到低排序。\n"
        f"问题: {question}\n"
        f"候选: {json.dumps(brief, ensure_ascii=False)}"
    )
    resp = client.chat.completions.create(
        model=RERANK_MODEL,
        messages=[
            {"role": "system", "content": "你是检索重排器，只输出JSON。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    try:
        order = json.loads(text)
        if not isinstance(order, list):
            return candidates
        id_to_doc = {i: d for i, d in enumerate(candidates)}
        reranked = [id_to_doc[i] for i in order if isinstance(i, int) and i in id_to_doc]
        for d in candidates:
            if d not in reranked:
                reranked.append(d)
        return reranked
    except Exception:
        return candidates


def retrieve_hybrid(question: str, role: str = "employee", dept: str = "general", top_k: int = TOP_K) -> List[Dict]:
    query_emb = embed_text(question)
    vec_hits = search_chunks(query_emb, RECALL_K)
    kw_hits = bm25_search(question, RECALL_K)

    vec_hits = [h for h in vec_hits if is_allowed(h, role, dept)]
    kw_hits = [h for h in kw_hits if is_allowed(h, role, dept)]

    fused = _fuse_results(vec_hits, kw_hits, RECALL_K)
    reranked = _rerank_with_llm(question, fused)
    return reranked[:top_k]
