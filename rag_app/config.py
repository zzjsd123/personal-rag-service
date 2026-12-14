import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR/".env")

MILVUS_URI = os.environ["MILVUS_URI"]
MILVUS_TOKEN = os.environ["MILVUS_TOKEN"]
MOONSHOT_API_KEY = os.environ["MOONSHOT_API_KEY"]
RERANK_MODEL_NAME="jinaai/jina-reranker-v2-base-multilingual"

EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_DIM=512
COLLECTION_NAME = "rag_notes"

CHUNK_SIZE=200
CHUNK_OVERLAP=30
SEPARATORS = ["\n\n", "\n", "。", "，", " "]

VECTOR_THRESHOLD = 0.55
RERANK_THRESHOLD =0.0
RRF_K = 60

MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
LLM_MODEL_NAME = "kimi-k2.6"
MAX_HISTORY_TURNS = 3