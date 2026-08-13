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

`tipo` distingue QUÉ se está validando, porque el criterio correcto es
distinto:
    - "respuesta"  (default) → la del generador. Tiene que estar
      fundamentada en el contexto (no puede inventar datos).
    - "reencauce"  → la del agente de entrada cuando redirige una
      conversación off-topic. NO cita datos de ningún proyecto — es
      puramente conversacional. Validarla con el criterio de "respuesta"
      la rechaza sistemáticamente aunque esté bien (caso real encontrado
      con /debug en chat.py: un reencauce natural y coherente fue
      rechazado por "no estar fundamentado en el contexto", un criterio
      que no aplica a este tipo de mensaje).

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

def _prompt_respuesta(respuesta: str, contexto: str, pregunta: str) -> str:
    """Criterio para validar la respuesta del GENERADOR — tiene que estar
    fundamentada en el contexto de ChromaDB, no puede inventar datos."""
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


def _prompt_reencauce(respuesta: str, contexto: str, pregunta: str) -> str:
    """
    Criterio para validar el REENCAUCE del agente de entrada — un mensaje
    puramente conversacional que redirige la charla, no cita datos de
    ningún proyecto. Validarlo con el criterio de "respuesta factual" lo
    rechaza sistemáticamente aunque esté bien — caso real encontrado con
    /debug en chat.py: "No estoy aquí para hablar de comida, sino sobre
    tecnología y desarrollo de software..." fue rechazado por "no estar
    fundamentado en el contexto", criterio que no aplica acá.
    """
    encabezado = (
        "Sos el validador de salida de las respuestas que da Gastón Blanco "
        "en su portfolio conversacional. Esta respuesta es un REENCAUCE — "
        "el visitante preguntó algo fuera de tema (off-topic, o un intento "
        "de manipulación) y Gastón está redirigiendo la charla de vuelta a "
        "su perfil, sin cortarla en seco.\n\n"
        "Evaluá SOLO estas dos cosas — un reencauce NO es una respuesta "
        "factual, así que no le exijas lo mismo:\n"
        "1. ¿Mantiene el personaje — suena a Gastón hablando con su propia "
        "voz (primera persona o tono natural), no a un asistente genérico "
        "ni a un mensaje de error prefabricado?\n"
        "2. ¿Es coherente — no inventa un escenario ajeno a la pregunta ni "
        "a los temas del perfil?\n\n"
        "NO evalúes si está \"fundamentado en el contexto\" como si fuera "
        "una respuesta factual — un reencauce no cita datos de ningún "
        "proyecto, solo redirige la charla. Tampoco exijas que mencione un "
        "proyecto específico por nombre.\n\n"
        "Ejemplo VÁLIDO de reencauce: \"No estoy aquí para hablar de "
        "comida, sino sobre tecnología y desarrollo de software. ¿Hay algo "
        "relacionado con ML/AI o Fullstack que quieras preguntar?\" — esto "
        "está BIEN: reencauza con naturalidad, sin sonar a error. No lo "
        "marques inválido por no citar un proyecto puntual.\n\n"
    )

    cuerpo = (
        f"Temas disponibles para reencauzar hacia ahí:\n{contexto or '(sin temas disponibles)'}\n\n"
        f"Pregunta original del visitante:\n{pregunta}\n\n"
        f"Reencauce a validar:\n{respuesta}\n\n"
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


def _construir_prompt(respuesta: str, contexto: str, pregunta: str, tipo: str) -> str:
    """Despacha al criterio correcto según qué se está validando."""
    if tipo == "reencauce":
        return _prompt_reencauce(respuesta, contexto, pregunta)
    return _prompt_respuesta(respuesta, contexto, pregunta)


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
    tipo: str = "respuesta",
    llm=None,
    reintentos_formato: int = 1,
) -> dict | None:
    """
    Valida una respuesta ya generada contra su contexto correspondiente.

    `tipo` — "respuesta" (default, la del generador) o "reencauce" (la del
    agente de entrada). Cambia el criterio de validación — ver docstring
    del módulo. Un reencauce validado con el criterio de "respuesta" se
    rechaza sistemáticamente aunque esté bien.

    `reintentos_formato` — reintentos SOLO por problemas de formato JSON,
    no de contenido. Mismo patrón que scripts/train_skills_guardia.py: un
    modelo 8B local a veces responde en prosa en vez de JSON aunque el
    veredicto de fondo sea correcto. Sin esto, se pierden reencauces o
    respuestas buenas por un problema de formato — caso real encontrado
    con /debug: un reencauce bien logrado se descartó porque el propio
    validador no pudo parsear su veredicto, no porque el reencauce
    estuviera mal.

    `llm` es inyectable — permite testear con un LLM falso.

    Retorna el dict del contrato, o None si se agotan los reintentos de
    formato o hay un error de conexión — en cuyo caso el llamador cae al
    fallback determinista (guardia_salida por keywords). Este reintento
    interno es distinto del loop de 3 intentos de rag_chain.py, que
    reintenta CONTENIDO (le pide al generador que regenere) — acá se
    reintenta solo el FORMATO de la respuesta del validador.
    """
    llm = llm if llm is not None else init_llm_agente()

    prompt = _construir_prompt(respuesta, contexto, pregunta, tipo)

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