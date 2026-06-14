from math import log
from typing import List, Dict, Optional, Tuple
import jieba
from app.vector_store import fetch_all_chunks

# Module-level cache: rebuilt on first query after invalidation.
_cache: Optional[Dict] = None


def invalidate_bm25_cache() -> None:
    global _cache
    _cache = None


def _tokenize(text: str) -> List[str]:
    return [t for t in jieba.cut(text) if t.strip()]


def _build_index(docs: List[Dict]) -> Dict:
    tokenized_docs = [_tokenize(d.get("chunk", "")) for d in docs]
    doc_lens = [len(toks) for toks in tokenized_docs]
    avgdl = sum(doc_lens) / max(len(doc_lens), 1)
    df: Dict[str, int] = {}
    for toks in tokenized_docs:
        for term in set(toks):
            df[term] = df.get(term, 0) + 1
    return {
        "docs": docs,
        "tokenized_docs": tokenized_docs,
        "avgdl": avgdl,
        "df": df,
        "n_docs": len(docs),
    }


def _get_index() -> Dict:
    global _cache
    if _cache is None:
        _cache = _build_index(fetch_all_chunks())
    return _cache


def bm25_search(query: str, top_k: int) -> List[Dict]:
    idx = _get_index()
    docs = idx["docs"]
    if not docs:
        return []

    tokenized_docs: List[List[str]] = idx["tokenized_docs"]
    avgdl: float = idx["avgdl"]
    df: Dict[str, int] = idx["df"]
    n_docs: int = idx["n_docs"]
    k1, b = 1.5, 0.75
    q_terms = _tokenize(query)

    scored: List[Tuple[float, Dict]] = []
    for i, doc in enumerate(docs):
        toks = tokenized_docs[i]
        if not toks:
            continue
        tf: Dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1

        score = 0.0
        dl = len(toks)
        for term in q_terms:
            if term not in tf:
                continue
            n_qi = df.get(term, 0)
            idf = log(1 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
            f_qi = tf[term]
            denom = f_qi + k1 * (1 - b + b * dl / max(avgdl, 1e-6))
            score += idf * (f_qi * (k1 + 1)) / max(denom, 1e-6)

        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "source": d.get("source", "unknown"),
            "chunk_id": d.get("chunk_id", -1),
            "chunk": d.get("chunk", ""),
            "acl_roles": d.get("acl_roles", "*"),
            "acl_depts": d.get("acl_depts", "*"),
            "score": float(s),
        }
        for s, d in scored[:top_k]
    ]
