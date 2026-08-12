"""
scripts/train_skills_guardia.py
--------------------------------
Fase B del Agente de Guardia — ver docs/AGENTE_GUARDIA.md secciones 4 y 5.

Genera el mapa temático (`data/skills_guardia.json`) que usa el Agente de
Entrada para juzgar relevancia, detectar cambios de proyecto y elegir un
tema nuevo cuando no hay proyecto activo.

Corre LOCAL, con Ollama corriendo (LLM + no solo embeddings). Nunca en
producción — mismo patrón que `eval_results.json`: se genera acá, se
commitea, la nube solo lo lee.

Flujo:
    1. Conecta a ChromaDB y trae todos los chunks con su metadata.
    2. Agrupa los chunks por metadata["fuente"] (un grupo por proyecto/tema).
    3. Por cada fuente, le pide a Ollama un resumen + vocabulario natural.
    4. Escribe data/skills_guardia.json.

Uso:
    docker compose -f docker/docker-compose.yml exec api \
        python scripts/train_skills_guardia.py

    (o corrido directo si tenés el entorno de dev con Ollama + ChromaDB
    accesibles desde tu máquina)
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# Asegura que la raíz del proyecto esté en el path — mismo patrón que rag_chain.py
sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
from app import config

# ── Configuración del script ──────────────────────────────────────────────────

# Límite de caracteres por fuente antes de mandarlos al LLM.
# Protege el contexto de un modelo local 8B — fuentes grandes (ej. "tecnologias"
# con 26 chunks) se truncan en vez de romper la llamada o perder calidad
# por contexto saturado.
MAX_CHARS_POR_FUENTE = 6000

RUTA_SALIDA = Path(__file__).parent.parent / "data" / "skills_guardia.json"


# ── Paso 1 — Leer y agrupar chunks por fuente ─────────────────────────────────

def _leer_chunks_agrupados() -> dict[str, list[str]]:
    """
    Trae todos los chunks de ChromaDB y los agrupa por metadata["fuente"].

    Usa el cliente de ChromaDB directo (no el wrapper de langchain_chroma)
    porque acá solo necesitamos documentos + metadata cruda, no un
    vectorstore con capacidad de búsqueda.

    Retorna: {"whatsapp_booking_bot": ["texto chunk 1", "texto chunk 2", ...], ...}
    """
    cliente    = chromadb.HttpClient(host=config.CHROMA_HOST, port=config.CHROMA_PORT)
    coleccion  = cliente.get_collection(config.CHROMA_COLLECTION)
    resultado  = coleccion.get(include=["documents", "metadatas"])

    agrupado: dict[str, list[str]] = defaultdict(list)
    for texto, metadata in zip(resultado["documents"], resultado["metadatas"]):
        fuente = metadata.get("fuente", "desconocida")
        agrupado[fuente].append(texto)

    return dict(agrupado)


# ── Paso 2 — Preparar el texto de cada fuente para el prompt ────────────────

def _concatenar_con_limite(textos: list[str], limite: int = MAX_CHARS_POR_FUENTE) -> str:
    """
    Une los chunks de una fuente en un solo texto, truncando si excede
    el límite. Trunca por chars, no por chunk completo — simple y suficiente
    para este uso (no es contenido que se muestra al usuario final).
    """
    concatenado = "\n\n".join(textos)
    if len(concatenado) > limite:
        print(f"  [train_skills] Truncando de {len(concatenado)} a {limite} chars")
        concatenado = concatenado[:limite]
    return concatenado


def _construir_prompt_resumen(fuente: str, texto: str) -> str:
    """
    Arma el prompt que le pide al LLM el resumen + vocabulario natural
    de una fuente. Pide JSON estricto, sin backticks ni texto extra —
    aunque el parser (_parsear_respuesta_llm) tolera que no se cumpla.
    """
    return f"""Sos un asistente que arma un mapa temático de un perfil profesional.

Te paso todos los fragmentos de texto que existen sobre el tema "{fuente}"
en la base de conocimiento de Gastón Blanco, desarrollador Fullstack
especializado en ML/AI.

Fragmentos:
{texto}

Tu tarea:
1. Resumir de qué trata este tema en 2-3 oraciones.
2. Armar una lista de 8 a 15 palabras o frases cortas que un visitante
   podría usar para preguntar sobre esto SIN mencionar "{fuente}" textualmente
   — sinónimos, tecnologías mencionadas, verticales de negocio si aplica.

Respondé ÚNICAMENTE con este JSON, sin texto antes ni después, sin backticks,
sin encabezados markdown ni viñetas — aunque el texto de arriba tenga su
propia estructura con títulos o listas, tu respuesta es un JSON plano:
{{"resumen": "...", "vocabulario_natural": ["...", "..."]}}
"""


# ── Paso 3 — Llamar al LLM y parsear la respuesta ────────────────────────────

def _parsear_respuesta_llm(texto: str) -> dict:
    """
    Parsea la respuesta del LLM, tolerando errores comunes de formato:
    backticks de markdown, prefijo "json", texto sobrante antes/después.
    Si no logra parsear de ninguna forma, devuelve valores vacíos —
    no rompe el pipeline, esa fuente queda sin resumen y se puede
    re-correr el script después de ajustar el prompt.

    Validado contra 6 casos límite típicos de un modelo 8B local
    (ver docs/AGENTE_GUARDIA.md, Fase B).
    """
    limpio = texto.strip()

    if limpio.startswith("```"):
        limpio = limpio.strip("`")
        if limpio.lower().startswith("json"):
            limpio = limpio[4:]
        limpio = limpio.strip()

    try:
        datos = json.loads(limpio)
        return {
            "resumen": datos.get("resumen", ""),
            "vocabulario_natural": datos.get("vocabulario_natural", []),
        }
    except json.JSONDecodeError:
        pass

    # Fallback — el modelo agregó texto antes/después del JSON.
    # Se extrae el primer bloque {...} encontrado en el texto.
    inicio = limpio.find("{")
    fin    = limpio.rfind("}")
    if inicio != -1 and fin != -1 and fin > inicio:
        try:
            datos = json.loads(limpio[inicio:fin + 1])
            return {
                "resumen": datos.get("resumen", ""),
                "vocabulario_natural": datos.get("vocabulario_natural", []),
            }
        except json.JSONDecodeError:
            pass

    print(f"  [train_skills] JSON inválido — respuesta cruda: {texto[:100]!r}")
    return {"resumen": "", "vocabulario_natural": []}


def _resumir_fuente(fuente: str, textos: list[str], llm, reintentos: int = 1) -> dict:
    """
    Orquesta el resumen de una sola fuente: arma el prompt, llama al LLM,
    parsea la respuesta. Si el parseo falla, reintenta con una instrucción
    más estricta antes de rendirse — el caso real más común es que el LLM
    imite la estructura markdown del texto fuente en vez de responder JSON.

    Atrapa errores de conexión con Ollama para que una fuente que falla
    no tire abajo todo el script.
    """
    texto_concatenado = _concatenar_con_limite(textos)
    prompt = _construir_prompt_resumen(fuente, texto_concatenado)

    resultado = {"resumen": "", "vocabulario_natural": []}
    intento = 0
    while intento <= reintentos:
        try:
            respuesta_cruda = llm.invoke(prompt)
        except Exception as e:
            print(f"  [train_skills] Error consultando LLM para '{fuente}': {e}")
            break

        resultado = _parsear_respuesta_llm(respuesta_cruda)
        if resultado["resumen"]:
            break

        intento += 1
        if intento <= reintentos:
            print(f"  [train_skills] Reintentando '{fuente}' con instrucción reforzada ({intento}/{reintentos})...")
            prompt += (
                "\n\nIMPORTANTE: tu respuesta anterior no fue JSON válido. "
                "Respondé ÚNICAMENTE el objeto JSON — sin encabezados, sin viñetas, "
                "sin texto adicional antes ni después."
            )

    resultado["fuente"] = fuente
    return resultado


# ── Inicialización del LLM ────────────────────────────────────────────────────

def _init_llm_ollama():
    """
    Conecta al Ollama local. Distinto del LLM de producción (HF Inference) —
    el training SIEMPRE usa Ollama local, sin importar MODEL_PROVIDER en .env,
    porque este script nunca corre en producción.
    """
    from langchain_ollama import OllamaLLM
    print(f"[train_skills] LLM: Ollama local — {config.MODEL_NAME}")
    return OllamaLLM(base_url=config.OLLAMA_BASE_URL, model=config.MODEL_NAME)


# ── Fusión con archivo existente (modo --fuente) ─────────────────────────────

def _cargar_json_existente() -> dict:
    """Carga skills_guardia.json si ya existe — para el modo --fuente."""
    if RUTA_SALIDA.exists():
        return json.loads(RUTA_SALIDA.read_text(encoding="utf-8"))
    return {"temas": []}


# ── Orquestación principal ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fuente",
        help="Reentrenar solo esta fuente puntual, sin repetir las demás "
             "(ej: --fuente sobre_este_sistema)",
    )
    args = parser.parse_args()

    print("[train_skills] Conectando a ChromaDB...")
    agrupado = _leer_chunks_agrupados()
    print(f"[train_skills] {len(agrupado)} fuentes encontradas: {sorted(agrupado.keys())}")

    if args.fuente:
        if args.fuente not in agrupado:
            print(f"[train_skills] '{args.fuente}' no existe en ChromaDB. "
                  f"Fuentes disponibles: {sorted(agrupado.keys())}")
            return
        agrupado = {args.fuente: agrupado[args.fuente]}
        print(f"[train_skills] Modo targeted — solo '{args.fuente}'")

    llm = _init_llm_ollama()

    temas_nuevos = []
    for fuente, textos in sorted(agrupado.items()):
        print(f"[train_skills] Resumiendo '{fuente}' ({len(textos)} chunks)...")
        tema = _resumir_fuente(fuente, textos, llm)
        if not tema["resumen"]:
            print(f"  [train_skills] ⚠️  '{fuente}' quedó sin resumen — revisar manualmente")
        temas_nuevos.append(tema)

    if args.fuente:
        # Fusiona con el archivo existente — solo reemplaza la fuente targeteada,
        # preserva los resúmenes ya buenos de las otras 11.
        salida = _cargar_json_existente()
        temas_por_fuente = {t["fuente"]: t for t in salida.get("temas", [])}
        for tema in temas_nuevos:
            temas_por_fuente[tema["fuente"]] = tema
        salida["temas"]      = list(temas_por_fuente.values())
        salida["fecha"]      = datetime.now().strftime("%Y-%m-%d")
        salida["modelo_llm"] = f"{config.MODEL_NAME} (ollama local)"
    else:
        salida = {
            "fecha":      datetime.now().strftime("%Y-%m-%d"),
            "modelo_llm": f"{config.MODEL_NAME} (ollama local)",
            "temas":      temas_nuevos,
        }

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    RUTA_SALIDA.write_text(
        json.dumps(salida, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[train_skills] Escrito {RUTA_SALIDA} con {len(salida['temas'])} temas")

    sin_resumen = [t["fuente"] for t in salida["temas"] if not t["resumen"]]
    if sin_resumen:
        print(f"[train_skills] ⚠️  Fuentes sin resumen — re-correr o revisar a mano: {sin_resumen}")


if __name__ == "__main__":
    main()