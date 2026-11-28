"""
app/config.py
-------------
Configuración centralizada del proyecto.
Todas las variables de entorno se leen desde aquí.
Ningún otro módulo llama a os.getenv() directamente.
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Carga .env desde la raíz del proyecto
load_dotenv(Path(__file__).parent.parent / ".env")

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_HOST            = os.getenv("OLLAMA_HOST", "ollama")
OLLAMA_PORT            = os.getenv("OLLAMA_PORT", "11434")
EMBEDDING_MODEL        = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MODEL_NAME             = os.getenv("MODEL_NAME", "phi3:mini")

OLLAMA_BASE_URL        = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"

# ── ChromaDB ──────────────────────────────────────────────────────────────────
CHROMA_HOST            = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT            = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION      = "gaston_rag"

# ── GitHub ────────────────────────────────────────────────────────────────────
GITHUB_TOKEN           = os.getenv("GITHUB_TOKEN")
GITHUB_USERNAME        = os.getenv("GITHUB_USERNAME", "gaxoblanco")

# ── HuggingFace ───────────────────────────────────────────────────────────────
HF_TOKEN               = os.getenv("HF_TOKEN")
HF_USERNAME            = os.getenv("HF_USERNAME", "gaxoblanco")

# ── RAG — parámetros de retrieval ─────────────────────────────────────────────
# Ver docs/MODELO.md sección 3 para guía de ajuste
RETRIEVAL_K       = int(os.getenv("RETRIEVAL_K", "8"))       # chunks devueltos
RETRIEVAL_FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "30")) # pool MMR antes de filtrar
RETRIEVAL_LAMBDA  = float(os.getenv("RETRIEVAL_LAMBDA", "0.6")) # 0=diversidad, 1=relevancia

# ── Provider de modelo ────────────────────────────────────────────────────────
# "ollama" | "huggingface" | "openai" (cualquier API OpenAI-compatible: Groq, OpenRouter...)
MODEL_PROVIDER      = os.getenv("MODEL_PROVIDER", "ollama")

# ── API OpenAI-compatible genérica (MODEL_PROVIDER=openai) ────────────────────
# Default: Groq (plan gratis con rate limits). Para OpenRouter:
#   LLM_BASE_URL=https://openrouter.ai/api/v1  LLM_MODEL=meta-llama/llama-3.1-8b-instruct:free
LLM_BASE_URL        = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY         = os.getenv("LLM_API_KEY")
LLM_MODEL           = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")

# ── HuggingFace Inference API ─────────────────────────────────────────────────
HF_INFERENCE_MODEL  = os.getenv("HF_INFERENCE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# Proveedor de inferencia de HF. "auto" deja que el router de HuggingFace elija
# el proveedor disponible para el modelo (server-side, según
# https://hf.co/settings/inference-providers) — si uno deja de servir el modelo,
# se cambia solo. Se puede fijar uno concreto ("groq", "deepinfra", ...) o una
# política de selección ("fastest", "cheapest").
HF_PROVIDER         = os.getenv("HF_PROVIDER", "auto")

# Endpoint OpenAI-compatible del router de HF. Se usa en vez de
# InferenceClient(provider=...) porque la resolución client-side de huggingface_hub
# depende del mapping del Hub (que puede venir vacío) y de su lista hardcodeada
# de proveedores; el router resuelve todo del lado del servidor.
HF_ROUTER_URL       = "https://router.huggingface.co/v1"


def hf_router_model() -> str:
    """Nombre de modelo para el router: 'modelo' (auto) o 'modelo:proveedor'."""
    if HF_PROVIDER in ("", "auto"):
        return HF_INFERENCE_MODEL
    return f"{HF_INFERENCE_MODEL}:{HF_PROVIDER}"


# Providers que se consumen vía endpoint OpenAI-compatible (mismo cliente HTTP).
API_PROVIDERS = ("huggingface", "openai")


def llm_endpoint() -> tuple[str, str, str]:
    """(base_url, api_key, model) del provider remoto según MODEL_PROVIDER."""
    if MODEL_PROVIDER == "huggingface":
        endpoint, var = (HF_ROUTER_URL, HF_TOKEN, hf_router_model()), "HF_TOKEN"
    elif MODEL_PROVIDER == "openai":
        endpoint, var = (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL), "LLM_API_KEY"
    else:
        raise ValueError(f"MODEL_PROVIDER='{MODEL_PROVIDER}' no usa endpoint remoto")
    if not endpoint[1]:
        raise ValueError(f"MODEL_PROVIDER={MODEL_PROVIDER} requiere {var} en .env")
    return endpoint
