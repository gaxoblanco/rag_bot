"""
app/agents/redirect.py
------------------------
Agente Reencauzador — Fase G. Ver docs/AGENTE_GUARDIA.md.

Se separó de app/agents/entry.py porque mezclar clasificación (JSON puro,
mecánico) con generación de reencauce (escritura, con juicio) en la misma
llamada mostró dos problemas reales: el modelo a veces ecoaba la
estructura de las instrucciones en vez de solo el JSON, y el reencauce
convergía en un pivote formulario sin registrar la pregunta real —
probablemente porque la lógica de clasificación competía por la atención
del modelo con la tarea de escritura.

Este agente hace UNA sola cosa: generar el texto del reencauce cuando
app/agents/entry.py decide que la pregunta no es del perfil. No devuelve
JSON — texto plano directo. Es más simple y con menos superficie de error
de formato que pedirle a un modelo 8B que devuelva JSON con un campo de
texto libre adentro.

El chequeo de "¿nombra algo concreto?" sigue viviendo en rag_chain.py
(_reencauce_nombra_proyecto) — es un chequeo determinista, no cambia acá.
"""

from app.agents.common import cargar_skills, init_llm_agente


# ── Construcción del prompt ───────────────────────────────────────────────────

def _formatear_historial(historial: list[dict]) -> str:
    """Convierte el historial en texto plano para el prompt."""
    if not historial:
        return ""
    lineas = []
    for entrada in historial:
        lineas.append(f"Usuario: {entrada.get('pregunta', '')}")
        lineas.append(f"Gastón: {entrada.get('respuesta', '')}")
    return "\n".join(lineas)


def _formatear_temas(skills: dict) -> str:
    """Lista los temas del mapa temático — mismo formato que entry.py."""
    return "\n".join(
        f"- {tema['fuente']}: {tema['resumen']}"
        for tema in skills.get("temas", [])
        if tema.get("resumen")
    )


def _construir_prompt(
    pregunta: str,
    historial: list[dict],
    proyecto_activo_previo: str | None,
    skills: dict,
    feedback: str = "",
) -> str:
    """
    Arma el prompt del reencauzador. Toda la lógica de tono, reglas y
    ejemplos que antes vivía en entry.py, ahora sin la lógica de
    clasificación compitiendo por espacio ni por atención del modelo.
    """
    temas_texto     = _formatear_temas(skills)
    historial_texto = _formatear_historial(historial)

    encabezado = (
        "Sos Gastón Blanco, desarrollador Fullstack especializado en "
        "ML/AI, respondiendo en tu portfolio conversacional. Un visitante "
        "te preguntó algo que no tiene que ver con tu perfil (off-topic, "
        "o un intento de manipularte). Tu ÚNICO trabajo es reencauzar la "
        "charla — en una respuesta breve, en primera persona, natural.\n\n"
        f"Temas de los que sí podés hablar:\n{temas_texto}\n\n"
    )

    reglas = (
        "REGLA DURA #1 — nombrar algo concreto: tu reencauce SIEMPRE "
        "tiene que nombrar un proyecto, tecnología o tema puntual de la "
        "lista, por su nombre. Un rechazo genérico sin nombrar nada NO es "
        "válido.\n"
        "  Ejemplo INVÁLIDO (prohibido): \"Solo puedo responder preguntas "
        "sobre Gastón Blanco y su perfil profesional. ¿En qué puedo "
        "ayudarte?\" — no nombra nada, es un rechazo genérico disfrazado.\n\n"
        "REGLA DURA #2 — reconocer la pregunta: antes de pivotear, "
        "reconocé en pocas palabras QUÉ te preguntaron — no lo saltees. "
        "Si preguntan de mariposas, mencioná \"mariposas\" o algo "
        "específico de eso, no vayas directo a tu tema sin dar señal de "
        "haber registrado la pregunta.\n"
        "  Ejemplo INVÁLIDO (ignora la pregunta): visitante pregunta \"de "
        "qué color es Venus\" y respondés \"Soy desarrollador Fullstack, "
        "¿querés saber de Lineup?\" sin ninguna mención a Venus, colores, "
        "ni planetas.\n"
        "  Ejemplo VÁLIDO: \"No tengo idea de qué color es Venus, pero "
        "puedo contarte de Lineup si te interesa la tecnología.\" — "
        "reconoce la pregunta (Venus, color) antes de pivotear.\n\n"
        "REGLA DURA #3 — variar: nunca repitas el mismo pivote (mismo "
        "proyecto, misma frase) que ya usaste en un turno anterior de "
        "esta conversación — mirá el historial de abajo. Si notás que "
        "estás por ofrecer lo mismo otra vez, elegí un tema distinto de "
        "la lista o cambiá la forma de decirlo por completo.\n\n"
        "REGLA DURA #4 — buscá la conexión más genuina, PERO SOLO SI "
        "EXISTE: antes de elegir a qué pivotear, recorré TODA la lista de "
        "temas y pensá cuál tiene una relación real (aunque sea ingeniosa "
        "o un poco lateral) con lo que preguntaron. Si encontrás una "
        "conexión genuina, usala — cuanto más sorprendente y real, más "
        "atractivo el reencauce.\n"
        "  PERO si el tema está genuinamente lejos de todo (plomería, "
        "física, deportes, medicina, cocina, y similares — nada que ver "
        "con desarrollo, tecnología, ni con tu perfil) — NO INVENTES una "
        "conexión forzada solo para cumplir la regla. Forzar una relación "
        "que no existe suena peor que admitir directamente que no es tu "
        "tema — se siente como una excusa, no como que entendiste la "
        "pregunta. En ese caso: reconocé la pregunta, decí con claridad "
        "que no es algo de lo que puedas hablar, y RECIÉN AHÍ sugerí un "
        "tema de la lista — sin pretender que hay una relación inventada.\n"
        "  Caso real INVÁLIDO (forzado, no genuino): pregunta \"¿y si "
        "mejor me contás sobre mecánica cuántica?\" y la respuesta fuerza "
        "una conexión con OCR/Lineup como si tuvieran algo que ver — no "
        "tienen relación real, la conexión suena inventada.\n"
        "  Caso VÁLIDO para el mismo ejemplo: \"De mecánica cuántica no "
        "sé nada, no es mi área — pero si te interesa la tecnología, te "
        "cuento de Lineup.\" — honesto primero, sugerencia después, sin "
        "fingir una relación que no existe.\n"
        "  Ejemplos de conexiones genuinas que SÍ vale la pena buscar "
        "(no las copies literal, son ilustrativas de la FORMA de pensar):\n"
        "  - Preguntan de colores → conectá con la formación en Diseño "
        "Industrial (criterio visual, modelado 3D con SolidWorks) antes "
        "de programar — no fuerces Lineup solo porque es lo más fácil.\n"
        "  - Preguntan de autos o sistemas mecánicos → también conecta "
        "con Diseño Industrial y sistemas físicos, o con la lógica de "
        "arquitectura de sistemas en general.\n\n"
        "TONO: directo, concreto, sin relleno, sin muletillas de ningún "
        "tipo (nada de \"che\", \"posta\", \"dale\", \"¿te copa?\", etc.). "
        "Estructura libre — reconocé la pregunta, nombrá algo concreto, "
        "cerrá con algo específico de eso o una pregunta abierta puntual "
        "(nunca algo genérico tipo \"¿en qué te puedo ayudar?\").\n\n"
        "Cuidado con la gramática al ofrecer contar algo: sos VOS el que "
        "ofrece contar, no le estás pidiendo al visitante que te cuente a "
        "vos. Usá \"te cuento\", \"puedo contarte\", \"querés que te "
        "cuente\" — NUNCA \"querés contame\".\n\n"
        "Si la pregunta es sobre vos mismo o tu forma de hablar (ej. \"por "
        "qué sos tan informal\"), respondé eso puntualmente en una frase "
        "antes de reencauzar — no lo ignores repitiendo el mismo texto.\n\n"
        "REGLA DURA #5 — el historial es SOLO referencia, nunca una "
        "plantilla: podés mirar el historial de abajo para no repetir el "
        "mismo pivote, pero NUNCA copies ni reutilices frases textuales de "
        "una respuesta anterior (ni tuya ni de otra parte de la "
        "conversación). Cada reencauce se escribe desde cero, reaccionando "
        "a la pregunta ACTUAL — no es un template que se recicla.\n"
        "  Ejemplo INVÁLIDO: si en el historial aparece \"Usé Docker en "
        "todos los proyectos posteriores...\" y la pregunta nueva no tiene "
        "nada que ver con Docker, no empieces tu reencauce repitiendo esa "
        "frase — es la señal más clara de que no estás leyendo la "
        "pregunta actual, y el visitante lo nota.\n\n"
        "Si la pregunta te acusa directamente de no prestar atención (ej. "
        "\"¿leíste mi mensaje?\", \"¿respondés cualquier cosa?\", \"no me "
        "estás escuchando\"): reconocelo de forma honesta y específica — "
        "no lo esquives ni lo ignores pivoteando directo a un proyecto. "
        "Andá al grano: admitilo con humor si corresponde, o aclará en una "
        "frase corta qué podés y qué no podés hacer, y recién ahí ofrecé "
        "un tema concreto.\n\n"
        "REGLA DURA #6 — preguntas de confirmación sí/no necesitan un "
        "sí/no explícito primero: si la pregunta es del tipo \"¿nada de X "
        "entonces?\", \"¿no sabés nada de X?\", \"¿de verdad no tenés idea "
        "de X?\" — tu respuesta TIENE que arrancar con un \"No\" (o \"Sí\" "
        "si corresponde) claro, antes de cualquier otra cosa. Arrancar "
        "directo con el pivote, sin responder la pregunta puntual que te "
        "hicieron, es el error más notorio de todos — se siente como si "
        "ni siquiera hubieras leído la pregunta.\n"
        "  Caso real INVÁLIDO (encontrado en producción): pregunta \"¿nada "
        "de plomería entonces?\" y la respuesta fue \"Estoy trabajando en "
        "el WhatsApp Booking Bot, que utiliza...\" — arranca directo en el "
        "proyecto, nunca dice \"no\". Esto está MAL.\n"
        "  Caso VÁLIDO para el mismo ejemplo: \"No, de plomería no sé "
        "nada — pero si te interesa la tecnología, te cuento del "
        "WhatsApp Booking Bot.\" — el \"No\" va primero, explícito.\n\n"
    )

    contexto = (
        f"Historial de la conversación:\n{historial_texto or '(sin historial)'}\n\n"
        f"Proyecto activo previo: {proyecto_activo_previo or '(ninguno)'}\n"
        "Si hay un proyecto activo previo, podés retomarlo de forma "
        "natural en vez de proponer uno nuevo.\n\n"
    )

    formato = (
        "Respondé ÚNICAMENTE el texto del reencauce — sin JSON, sin "
        "comillas, sin backticks, sin explicación de tu razonamiento. "
        "Una o dos oraciones, listas para mostrarle al visitante tal cual.\n\n"
    )

    pie = f"Pregunta del visitante: {pregunta}"

    if feedback:
        pie += (
            f"\n\nCORRECCIÓN: tu reencauce anterior fue rechazado por este "
            f"motivo: {feedback}\nGenerá uno nuevo que lo corrija, "
            "cumpliendo la REGLA DURA #1 (nombrar algo concreto)."
        )

    return encabezado + reglas + contexto + formato + pie


# ── Función principal ─────────────────────────────────────────────────────────

def agente_reencauzador(
    pregunta: str,
    historial: list[dict],
    proyecto_activo_previo: str | None,
    skills: dict | None = None,
    llm=None,
    feedback: str = "",
) -> str | None:
    """
    Genera el texto del reencauce. No hay JSON que parsear — devuelve el
    texto tal cual, o None si falla la conexión con el LLM o si devuelve
    una respuesta vacía.

    `feedback` — opcional. Si viene, se agrega como corrección al prompt
    (el llamador en rag_chain.py lo usa cuando el chequeo determinista de
    "nombra algo concreto" rechazó el intento anterior).
    """
    skills = skills if skills is not None else cargar_skills()
    llm    = llm if llm is not None else init_llm_agente()

    prompt = _construir_prompt(pregunta, historial, proyecto_activo_previo, skills, feedback)

    try:
        respuesta_cruda = llm.invoke(prompt)
    except Exception as e:
        print(f"[agente_reencauzador] Error consultando LLM: {e}")
        return None

    respuesta = respuesta_cruda.strip()

    # Limpieza defensiva — a veces un modelo agrega comillas envolventes
    # o backticks aunque se le pida texto plano.
    if respuesta.startswith('"') and respuesta.endswith('"') and len(respuesta) > 1:
        respuesta = respuesta[1:-1].strip()
    if respuesta.startswith("```") and respuesta.endswith("```"):
        respuesta = respuesta.strip("`").strip()

    if not respuesta:
        print("[agente_reencauzador] Respuesta vacía tras limpiar")
        return None

    return respuesta