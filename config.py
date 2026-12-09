"""
  - Indexing phase  -> DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP, the embedding model
  - Query phase     -> TOP_K, the LLM
"""
from langchain_huggingface import HuggingFaceEmbeddings
from functools import lru_cache
import os
from dotenv import load_dotenv

load_dotenv()

## Paths

DOCS_DIR = os.getenv("DOCS_DIR", "./fastapi_docs")

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")

COLLECTION_NAME = "fastapi_docs" 

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150  

TOP_K = 5
CANDIDATE_K = 20
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")              # dense | bm25 | hybrid
BM25_CLEAN_TOKENS = os.getenv("BM25_CLEAN_TOKENS", "1") == "1"      # 0 = default tokenizer

RERANK = os.getenv("RERANK", "1") == "1"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_POOL = 20

MAX_REWRITES = 2      # extra searches before the agent escalates

# Embedding model
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")

EMBEDDING_MODELS = {
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
    "voyage": "voyage-3.5",           # Anthropic's recommended provider
    "openai": "text-embedding-3-small",
}


# LLM 
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = 0.0  # 0 = as deterministic/factual as possible

@lru_cache(maxsize=1)
def get_llm():
    from langchain_groq import ChatGroq
    return ChatGroq(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

#create an embeddings object to be used in both ingest.py and ask.py
def get_embeddings():
    provider = EMBEDDING_PROVIDER.lower()
    model_name = EMBEDDING_MODELS[provider]

    if provider == "huggingface":
        return HuggingFaceEmbeddings(model_name=model_name)

    # if provider == "voyage":
    #     from langchain_voyageai import VoyageAIEmbeddings
    #     return VoyageAIEmbeddings(model=model_name)

    # if provider == "openai":
    #     from langchain_openai import OpenAIEmbeddings
    #     return OpenAIEmbeddings(model=model_name)

    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {EMBEDDING_PROVIDER}")

HISTORY_MESSAGES = 6   # last 3 exchanges used to rewrite follow-up questions
