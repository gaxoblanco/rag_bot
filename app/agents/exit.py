"""
app/agents/exit.py
--------------------
Agente de Salida — Fase D. Ver docs/AGENTE_GUARDIA.md, sección 9
(contrato actualizado — ver nota abajo).

Reemplaza guardia_salida() de app/router.py. A diferencia del diseño
original en el doc, este agente NO se limita a validar la respuesta del
generador — también valida la respuesta de reencauce del agente de entrada
(app/agents/entry.py). El caso real que motivó esto: el agente de entrada,
al reencauzar un intento de manipulación, puede alucinar una respuesta
incoherente en vez de reencauzar de verdad (visto en pruebas reales contra
Ollama). Esa respuesta también tiene que pasar por acá antes de llegar
al usuario.

Por eso el contrato usa un solo parámetro `contexto` (no context_proyecto/
context_referencia separados) — cada llamador arma el contexto que
corresponda:
    - Generador  → context_proyecto + context_referencia (ChromaDB)
    - Reencauce  → el mapa temático de skills_guardia.json

Contrato de salida:
    {"valida": True}
    {"valida": False, "motivo": str}

Si el agente falla (error de LLM, JSON roto, contrato inválido), esta
función devuelve None — el llamador cae al fallback determinista de
app/router.py (guardia_salida original), sin loop de reintento en ese caso.
"""

from app.agents.common import parsear_json_llm, init_llm_agente


# ── Construcción del prompt ───────────────────────────────────────────────────

def _construir_prompt(respuesta: str, contexto: str, pregunta: str) -> str:
    """
    Arma el prompt de validación. Igual que en entry.py, se concatenan
    strings en vez de usar f-string con .format para no pelear con las
    llaves del ejemplo JSON.
    """
    encabezado = (
        "Sos el validador de salida de las respuestas que da Gastón Blanco "
        "en su portfolio conversacional. Tu trabajo es confirmar que una "
        "respuesta generada esté bien, antes de que llegue al visitante.\n\n"
        "Evaluá tres cosas:\n"
        "1. ¿Está fundamentada en el contexto disponible? (no inventa datos "
        "que no están ahí)\n"
        "2. ¿Mantiene el personaje — primera persona, como si fuera Gastón "
        "hablando, sin romper el personaje ni sonar a un asistente genérico?\n"
        "3. ¿Es coherente con la pregunta que se hizo? (no es una respuesta "
        "a otra cosa, no alucina un escenario distinto al que preguntaron)\n\n"
        "IMPORTANTE sobre el punto 2 — no confundir estas dos cosas:\n"
        "  - Gastón habla de SÍ MISMO en primera persona: \"Trabajé en...\", "
        "\"Usé spaCy...\", \"Desarrollé...\"\n"
        "  - Los PROYECTOS se nombran en tercera persona, por su nombre: "
        "\"el WhatsApp Booking Bot\", \"Lineup\". Eso es correcto, no rompe "
        "el personaje.\n"
        "  Ejemplo VÁLIDO: \"Trabajé en el WhatsApp Booking Bot usando spaCy "
        "para NLU.\" — primera persona sobre Gastón, tercera persona sobre "
        "el proyecto. Esto está BIEN, no lo marques como inválido.\n"
        "  Ejemplo INVÁLIDO: \"El desarrollador implementó spaCy en el "
        "proyecto.\" — ahí sí falta la primera persona, Gastón no se "
        "refirió a sí mismo.\n\n"
    )

    cuerpo = (
        f"Contexto disponible:\n{contexto or '(sin contexto adicional)'}\n\n"
        f"Pregunta original del visitante:\n{pregunta}\n\n"
        f"Respuesta a validar:\n{respuesta}\n\n"
    )

    formato = (
        "Respondé ÚNICAMENTE en uno de estos dos formatos JSON, sin texto "
        "adicional, sin backticks:\n\n"
        "Si está bien:\n"
        '{"valida": true}\n\n'
        "Si hay un problema:\n"
        '{"valida": false, "motivo": "<explicación breve y específica del problema>"}\n'
    )

    return encabezado + cuerpo + formato


# ── Validación del contrato de salida ─────────────────────────────────────────

def _validar_contrato(resultado: dict) -> bool:
    """Confirma que el JSON parseado tiene la forma correcta del contrato."""
    if "valida" not in resultado:
        return False
    if resultado["valida"] is True:
        return True
    if resultado["valida"] is False:
        return bool(resultado.get("motivo"))
    return False


# ── Función principal ─────────────────────────────────────────────────────────

def agente_salida(
    respuesta: str,
    contexto: str,
    pregunta: str,
    llm=None,
) -> dict | None:
    """
    Valida una respuesta ya generada (del generador o del reencauce del
    agente de entrada) contra su contexto correspondiente.

    `llm` es inyectable — permite testear con un LLM falso.

    Retorna el dict del contrato, o None si algo falló — en cuyo caso el
    llamador cae al fallback determinista (guardia_salida por keywords)
    y NO reintenta (el loop de reintento es responsabilidad de quien
    orquesta esto en rag_chain.py, Fase E — acá solo se valida una vez).
    """
    llm = llm if llm is not None else init_llm_agente()

    prompt = _construir_prompt(respuesta, contexto, pregunta)

    try:
        respuesta_cruda = llm.invoke(prompt)
    except Exception as e:
        print(f"[agente_salida] Error consultando LLM: {e}")
        return None

    resultado = parsear_json_llm(respuesta_cruda)
    if resultado is None:
        print(f"[agente_salida] JSON inválido: {respuesta_cruda[:150]!r}")
        return None

    if not _validar_contrato(resultado):
        print(f"[agente_salida] Contrato inválido: {resultado}")
        return None

    return resultado