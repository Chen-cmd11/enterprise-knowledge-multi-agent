import os
import httpx
from openai import OpenAI
from app.config import LLM_API_KEY, LLM_BASE_URL

# Avoid pymilvus reading an incompatible MILVUS_URI env value on import paths.
os.environ.pop("MILVUS_URI", None)


def get_client() -> OpenAI:
    if not LLM_API_KEY:
        raise ValueError("LLM_API_KEY is empty. Please set it in .env")

    http_client = httpx.Client(trust_env=False, timeout=60.0)
    return OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, http_client=http_client)
