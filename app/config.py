import os
from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
CHAT_MODEL = os.getenv("CHAT_MODEL", "deepseek-chat")
RERANK_MODEL = os.getenv("RERANK_MODEL", "")

DATA_DIR = os.getenv("DATA_DIR", "./data")
TOP_K = int(os.getenv("TOP_K", "4"))
RECALL_K = int(os.getenv("RECALL_K", "10"))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "0.6"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.4"))

MILVUS_URI = os.getenv("VECTOR_DB_URI", "./data/milvus_lite.db")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "enterprise_kb")
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "1024"))

AUDIT_LOG_PATH = os.getenv("AUDIT_LOG_PATH", "./data/audit.log")
