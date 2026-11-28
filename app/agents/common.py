"""
app/agents/common.py
---------------------
Funciones compartidas por los agentes de guardia (entrada, salida).
Ver docs/AGENTE_GUARDIA.md.

No hay lógica de negocio acá — solo infraestructura reusada por ambos
agentes: carga del mapa temático, parseo robusto de JSON, e inicialización
del LLM.
"""

import json
from pathlib import Path

from app import config

RUTA_SKILLS = Path(__file__).parent.parent.parent / "data" / "skills_guardia.json"


# ── Carga del mapa temático ───────────────────────────────────────────────────

def cargar_skills() -> dict:
    """
    Carga el mapa temático generado por scripts/train_skills_guardia.py
    (Fase B). Es el contexto fijo del agente de entrada — no vuelve a
    consultar ChromaDB en cada turno.

    Lanza FileNotFoundError con mensaje claro si no se corrió la Fase B
    todavía, en vez de un error críptico más adelante.
    """
    if not RUTA_SKILLS.exists():
        raise FileNotFoundError(
            f"No existe {RUTA_SKILLS}. "
            "Correr scripts/train_skills_guardia.py primero (Fase B)."
        )
    return json.loads(RUTA_SKILLS.read_text(encoding="utf-8"))


# ── Parseo robusto de JSON ────────────────────────────────────────────────────
# Misma lógica que scripts/train_skills_guardia.py, validada contra 6 casos
# límite de un modelo 8B local (backticks, texto sobrante, etc.).
# Acá devuelve None en vez de un dict con valores vacíos — el contrato de
# cada agente varía, así que quien llama decide cuál es el fallback correcto.

def parsear_json_llm(texto: str) -> dict | None:
    """Parsea la respuesta de un agente. Devuelve None si no logra parsear."""
    limpio = texto.strip()

    if limpio.startswith("```"):
        limpio = limpio.strip("`")
        if limpio.lower().startswith("json"):
            limpio = limpio[4:]
        limpio = limpio.strip()

    try:
        return json.loads(limpio)
    except json.JSONDecodeError:
        pass

    # Fallback — el modelo agregó texto antes/después del JSON
    inicio = limpio.find("{")
    fin    = limpio.rfind("}")
    if inicio != -1 and fin != -1 and fin > inicio:
        try:
            return json.loads(limpio[inicio:fin + 1])
        except json.JSONDecodeError:
            pass

    return None


# ── Inicialización del LLM del agente ─────────────────────────────────────────

def init_llm_agente():
    """
    Inicializa el LLM que usan los agentes de guardia en inferencia
    (no confundir con el training de la Fase B, que SIEMPRE usa Ollama local).

    Reusa el mismo switch MODEL_PROVIDER que ya usa app/rag_chain.py para el
    generador — el VPS de producción no tiene GPU, así que los agentes no
    pueden depender de que Ollama esté disponible ahí. En dev, si
    MODEL_PROVIDER=ollama, corren en Ollama local igual que el generador.
    """
    if config.MODEL_PROVIDER in config.API_PROVIDERS:
        from huggingface_hub import InferenceClient

        base_url, api_key, model = config.llm_endpoint()

        class _AgenteHF:
            def invoke(self, prompt: str) -> str:
                client = InferenceClient(base_url=base_url, api_key=api_key)
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=512,
                )
                return response.choices[0].message.content

        return _AgenteHF()

    if config.MODEL_PROVIDER == "ollama":
        from langchain_ollama import OllamaLLM
        return OllamaLLM(base_url=config.OLLAMA_BASE_URL, model=config.MODEL_NAME)

    raise ValueError(
        f"MODEL_PROVIDER='{config.MODEL_PROVIDER}' no reconocido. "
        "Valores válidos: 'huggingface' | 'openai' | 'ollama'"
    )
