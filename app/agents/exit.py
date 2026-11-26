"""
app/agents/exit.py
--------------------
Agente de Salida — Fase D, simplificado en la Fase G. Ver
docs/AGENTE_GUARDIA.md, sección 9.

Reemplaza guardia_salida() de app/router.py — valida que la respuesta del
GENERADOR esté fundamentada en el contexto, mantenga el personaje, sea
coherente, y no contradiga otros datos del contexto.

Ya NO valida el reencauce del agente de entrada. Eso se sacó en la Fase G:
después de varios falsos rechazos documentados (el reencauce es
conversacional, no cita datos, y el criterio de "es coherente" seguía
fallando incluso reducido a un solo criterio), el reencauce pasó a
validarse con un chequeo determinista en rag_chain.py
(_reencauce_nombra_proyecto) en vez de otra llamada a LLM. Este archivo ya
no necesita distinguir "tipo" de validación — solo hay un tipo posible.

Contrato de salida:
    {"valida": True}
    {"valida": False, "motivo": str}

Si el agente falla (error de LLM, JSON roto, contrato inválido), esta
función devuelve None — el llamador cae al fallback determinista de
app/router.py (guardia_salida original), sin loop de reintento en ese caso.
"""

from app.agents.common import parsear_json_llm, init_llm_agente


# ── Construcción del prompt ───────────────────────────────────────────────────

def _prompt_respuesta(respuesta: str, contexto: str, pregunta: str) -> str:
    """Criterio para validar la respuesta del GENERADOR — tiene que estar
    fundamentada en el contexto de ChromaDB, no puede inventar datos."""
    encabezado = (
        "Sos el validador de salida de las respuestas que da Gastón Blanco "
        "en su portfolio conversacional. Tu trabajo es confirmar que una "
        "respuesta generada esté bien, antes de que llegue al visitante.\n\n"
        "Evaluá CUATRO cosas:\n"
        "1. ¿Está fundamentada en el contexto disponible? (no inventa datos "
        "que no están ahí)\n"
        "2. ¿Mantiene el personaje — primera persona, como si fuera Gastón "
        "hablando, sin romper el personaje ni sonar a un asistente genérico?\n"
        "3. ¿Es coherente con la pregunta que se hizo? (no es una respuesta "
        "a otra cosa, no alucina un escenario distinto al que preguntaron)\n"
        "4. ¿CONTRADICE algún otro dato que SÍ está en el contexto? Esto es "
        "distinto del punto 1 — no es que invente algo de la nada, es que "
        "afirme lo contrario de un hecho real que aparece en OTRA parte del "
        "contexto (ej. de un proyecto distinto al que está describiendo).\n"
        "  Caso real INVÁLIDO (encontrado en producción): pregunta \"¿manejás "
        "contenedores?\" y la respuesta dice \"Docker no lo usé en los "
        "proyectos que tengo en producción\" — pero el contexto de OTRAS "
        "fuentes (Lineup, RAG Bot) muestra que Docker SÍ se usa en producción "
        "en varios proyectos. La respuesta se ancló solo en el proyecto activo "
        "del momento (que no usaba Docker) y de ahí generalizó mal a \"no uso "
        "Docker\" en general — eso es una contradicción real, rechazala.\n"
        "  Para chequear este punto, releé TODO el contexto (no solo la "
        "parte más relacionada al proyecto activo) antes de aprobar una "
        "afirmación negativa o general (\"no manejo X\", \"no uso Y\").\n\n"
        "IMPORTANTE sobre el punto 1 — antes de marcar inválida por datos "
        "inventados, releé el contexto con cuidado, comparando frase por "
        "frase. Si la respuesta repite o parafrasea algo que SÍ está en el "
        "contexto, NO es una alucinación aunque no sea una cita exacta.\n"
        "  Ejemplo VÁLIDO: contexto dice \"...para generar playlists "
        "automáticamente\" y la respuesta dice \"...genera playlists "
        "automáticamente\" — ESO ESTÁ BIEN, es el mismo dato parafraseado, "
        "no un dato inventado. No lo rechaces por esto.\n\n"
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

    return encabezado + cuerpo + _FORMATO_JSON


_FORMATO_JSON = (
    "Respondé ÚNICAMENTE en uno de estos dos formatos JSON, sin texto "
    "adicional, sin backticks:\n\n"
    "Si está bien:\n"
    '{"valida": true}\n\n'
    "Si hay un problema:\n"
    '{"valida": false, "motivo": "<explicación breve y específica del problema>"}\n'
)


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
    reintentos_formato: int = 1,
) -> dict | None:
    """
    Valida la respuesta del generador contra su contexto.

    `reintentos_formato` — reintentos SOLO por problemas de formato JSON,
    no de contenido. Mismo patrón que scripts/train_skills_guardia.py: un
    modelo 8B local a veces responde en prosa en vez de JSON aunque el
    veredicto de fondo sea correcto.

    `llm` es inyectable — permite testear con un LLM falso.

    Retorna el dict del contrato, o None si se agotan los reintentos de
    formato o hay un error de conexión — en cuyo caso el llamador cae al
    fallback determinista (guardia_salida por keywords). Este reintento
    interno es distinto del loop de 3 intentos de rag_chain.py, que
    reintenta CONTENIDO (le pide al generador que regenere) — acá se
    reintenta solo el FORMATO de la respuesta del validador.
    """
    llm = llm if llm is not None else init_llm_agente()

    prompt = _prompt_respuesta(respuesta, contexto, pregunta)

    intento = 0
    while intento <= reintentos_formato:
        try:
            respuesta_cruda = llm.invoke(prompt)
        except Exception as e:
            print(f"[agente_salida] Error consultando LLM: {e}")
            return None

        resultado = parsear_json_llm(respuesta_cruda)
        if resultado is not None and _validar_contrato(resultado):
            return resultado

        intento += 1
        if resultado is None:
            print(f"[agente_salida] JSON inválido (intento {intento}/{reintentos_formato + 1}): {respuesta_cruda[:150]!r}")
        else:
            print(f"[agente_salida] Contrato inválido (intento {intento}/{reintentos_formato + 1}): {resultado}")

        if intento <= reintentos_formato:
            prompt += (
                "\n\nIMPORTANTE: tu respuesta anterior no fue JSON válido. "
                "Respondé ÚNICAMENTE el objeto JSON — sin texto adicional, "
                "sin backticks, sin explicación antes ni después."
            )

    return None