from pathlib import Path
from typing import List, Dict
from pymilvus import MilvusClient
from app.config import MILVUS_URI, MILVUS_TOKEN, MILVUS_COLLECTION, VECTOR_DIM


def _make_client() -> MilvusClient:
    if MILVUS_URI.endswith('.db'):
        Path(MILVUS_URI).parent.mkdir(parents=True, exist_ok=True)
        return MilvusClient(uri=MILVUS_URI)
    if MILVUS_TOKEN:
        return MilvusClient(uri=MILVUS_URI, token=MILVUS_TOKEN)
    return MilvusClient(uri=MILVUS_URI)


_client: MilvusClient = _make_client()


def ensure_collection() -> None:
    if _client.has_collection(MILVUS_COLLECTION):
        return
    _client.create_collection(
        collection_name=MILVUS_COLLECTION,
        dimension=VECTOR_DIM,
        metric_type="COSINE",
        consistency_level="Strong",
        auto_id=True,
        enable_dynamic_field=True,
    )


def recreate_collection() -> None:
    if _client.has_collection(MILVUS_COLLECTION):
        _client.drop_collection(MILVUS_COLLECTION)
    ensure_collection()


def insert_chunks(items: List[Dict]) -> None:
    if not items:
        return
    _client.insert(collection_name=MILVUS_COLLECTION, data=items)


def fetch_all_chunks(limit: int = 10000) -> List[Dict]:
    return _client.query(
        collection_name=MILVUS_COLLECTION,
        filter="",
        output_fields=["source", "chunk_id", "chunk", "acl_roles", "acl_depts"],
        limit=limit,
    )


def search_chunks(query_vector: List[float], top_k: int) -> List[Dict]:
    res = _client.search(
        collection_name=MILVUS_COLLECTION,
        data=[query_vector],
        limit=top_k,
        output_fields=["source", "chunk_id", "chunk", "acl_roles", "acl_depts"],
    )
    hits = []
    for h in res[0]:
        entity = h.get("entity", {})
        hits.append(
            {
                "source": entity.get("source", "unknown"),
                "chunk_id": entity.get("chunk_id", -1),
                "chunk": entity.get("chunk", ""),
                "acl_roles": entity.get("acl_roles", "*"),
                "acl_depts": entity.get("acl_depts", "*"),
                "score": float(h.get("distance", 0.0)),
            }
        )
    return hits
