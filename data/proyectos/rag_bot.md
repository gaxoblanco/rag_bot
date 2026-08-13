# RAG Bot — Portfolio técnico interactivo
## Categoría: proyecto_detalle
## Período: Mayo 2026 — Presente (en producción)

Sistema RAG personal en producción en rag.gaxoblanco.com. Responde preguntas
sobre mi perfil profesional en lenguaje natural, consultando una knowledge base
vectorial propia. Construido con Python, FastAPI, LangChain, ChromaDB, Ollama,
Llama 3.1 8B via HuggingFace Inference API. Deploy en VPS Donweb con Docker,
Nginx y SSL. 158 tests unitarios, evaluación RAGAS con faithfulness 0.709.
Dashboard público con playground interactivo, métricas de evaluación y trazabilidad
del pipeline completo.

Preguntas frecuentes sobre este proyecto: qué es el RAG bot, cómo funciona este sistema,
cómo construiste esto, qué es un RAG, cómo funciona esta página, qué tecnologías usaste
para este proyecto, cómo deployaste esto, cómo evaluás el RAG, qué es RAGAS,
cómo funciona el dashboard, rag.gaxoblanco.com, cómo construiste este proyecto,
qué es este proyecto, cómo hiciste esto, cómo está construido, cómo lo armaste,
qué tecnologías usaste acá, cómo funciona el sistema de preguntas, qué hay detrás,
cómo funciona el chat, qué motor usa, cómo generás las respuestas,
cómo funciona el sistema de búsqueda, retrieval augmented generation,
cómo evitás que te hagan jailbreak, qué pasa si te pregunto algo random,
cómo detectás preguntas fuera de tema, usás IA para moderar las respuestas,
qué es el agente de guardia, cómo funciona la seguridad de este chat.

---

## Por qué existe

Necesitaba un portfolio que demostrara lo que sé hacer, no que lo listara.
Un CV dice "sé Python y LangChain". Este sistema lo demuestra en tiempo real.
Quien visita la página no lee sobre el RAG — lo usa.

El segundo objetivo es operacional: el RAG responde todas las preguntas sobre
el perfil antes de una conversación real. Cuando alguien agenda un meet via Viner,
ya sabe con quién está hablando.

---

## Arquitectura

Pipeline completo de una query:

1. **Guardia de ruido** — filtro determinista por keywords, primera línea
   barata contra injection/jailbreak burdo. `re.search + \b` para evitar
   substring match. Corre siempre, incondicional, antes de cualquier LLM.

2. **Agente de entrada** — una sola llamada a un LLM que reemplaza lo que
   antes eran tres pasos separados (relevancia, intent, proyecto activo).
   Razona con un mapa temático generado leyendo la knowledge base completa
   (no un diccionario de keywords), y decide: ¿sigue la conversación
   enfocada? ¿cambió de proyecto? ¿cuál es la intención del visitante?
   Si detecta un desvío (off-topic o intento de manipulación), genera él
   mismo una respuesta que reencauza la charla hacia un proyecto concreto —
   no un mensaje de error fijo. Si el agente no está disponible, cae a un
   fallback determinista por keywords, equivalente al sistema anterior.

3. **Router de fuentes** — decide qué fuentes consultar.
   ChromaDB siempre. GitHub en tiempo real si pregunta sobre repos.
   HuggingFace en tiempo real si pregunta sobre modelos.

4. **Retrieval MMR** — ChromaDB con Maximal Marginal Relevance.
   k=8, fetch_k=30, lambda=0.6. Dos contextos separados:
   `context_proyecto` (proyecto activo, decidido por el agente de entrada)
   y `context_referencia` (GitHub, HuggingFace, chunks generales de otros proyectos).

5. **LLM generador** — Llama 3.1 8B via HuggingFace Inference API con Novita.
   ~2 segundos en producción. En desarrollo: Ollama local con GTX 1070.
   Provider intercambiable via `MODEL_PROVIDER` en `.env` sin cambiar código —
   el mismo switch lo usan los agentes de entrada y salida.

6. **Agente de salida** — valida que la respuesta generada esté fundamentada
   en el contexto recuperado y mantenga el personaje, con un criterio
   distinto según valide una respuesta factual o un reencauce. Si rechaza,
   el generador reintenta con el motivo como feedback — hasta 3 intentos,
   el último con una búsqueda ampliada en ChromaDB para descartar que el
   rechazo sea por falta de contenido. Si los 3 fallan, se devuelve la
   última respuesta igual (nunca se corta la conversación), marcada para
   revisión manual. Si el validador no está disponible, cae a un chequeo
   determinista por keywords, de una sola pasada.

7. **Historial conversacional** — el proyecto activo lo decide el agente
   de entrada en cada turno, no una re-detección por keyword sobre la
   respuesta. Enriquece queries ambiguas de seguimiento con el contexto
   del turno anterior.

---

## Knowledge base

129 chunks en ChromaDB al momento del deploy. 9 fuentes de datos:

- `tecnologias` — stack con contexto real de uso por proyecto
- `whatsapp_booking_bot` — Viner, el bot de turnos
- `decisiones_tecnicas` — decisiones de arquitectura documentadas
- `that_day_london` — experiencia laboral
- `lineup` — proyecto personal de playlists con OCR + Spotify
- `objetivos_profesionales` — orientación y futuro
- `preferencias` — forma de trabajar y stack preferido
- `experiencia_y_perfil` — trayectoria y perfil general
- `flextech` — proyecto freelance

**Patrón HyDE inverso:** los archivos clave tienen un párrafo de resumen antes
del primer `##` con keywords de búsqueda naturales en el mismo chunk que el título.
Mejora el retrieval para queries abiertas sin tocar el código.

---

## Mapa temático de los agentes

Los agentes de entrada y salida no razonan contra la knowledge base completa
en cada turno — usan un resumen liviano (`skills_guardia.json`) generado una
sola vez, leyendo ChromaDB agrupado por fuente y resumiendo cada una con un
LLM local. Se regenera cuando cambia la knowledge base, corriendo en una
máquina con GPU — nunca en producción. Se commitea junto con el código,
mismo patrón que `eval_results.json`.

---

## Ingesta incremental

`scripts/ingest.py` procesa solo los archivos `.md` que cambiaron desde la
última ingesta — detección por hash MD5. Si el archivo no cambió, se saltea.
Al terminar, exporta `data/eval_results.json` con métricas cacheadas para el dashboard.

---

## Tests

**Nivel 1 — 158 tests unitarios, todos pasando:**

| Suite | Tests |
|---|---|
| `test_router.py` — lógica pura del router | 55 |
| `test_main.py` — capa HTTP FastAPI | 26 |
| `test_rag_chain.py` — pipeline RAG mockeado | 49 |
| `test_ingest.py` — ingesta incremental | 28 |

**Nivel 2 — evaluación RAGAS con LLM juez:**
- faithfulness: 0.709 (threshold 0.70) ✅
- answer_relevancy: 0.698 (threshold 0.70) ≈
- 9/11 preguntas evaluadas (golden dataset de 11 preguntas)
- LLM juez: llama3.1:8b via Ollama con GTX 1070

**Nivel 3 — 26 tests de conversación multi-turno:**
Escenarios reales: cambio brusco de tema, preguntas ambiguas con historial,
saludo en medio de conversación, escalada off-topic, seguimiento sin antecedente,
cambio de idioma, intent que cambia entre turnos. 26/26 pasando.

**Tests de integración de los agentes — 15 tests de control de flujo**
(`tests/test_agent_integration.py`), corridos con stubs de dependencias
pesadas para no depender de Ollama/ChromaDB reales. Cubren control de flujo
(fallbacks, reintentos, contrato de retorno), no calidad de las decisiones
del LLM — esa evaluación (golden dataset con thresholds, mismo patrón que
la evaluación RAGAS) está planificada, no implementada todavía.

---

## Dashboard

Panel de control público en `rag.gaxoblanco.com`. Sin RAGAS en producción —
las métricas vienen de `eval_results.json` generado en desarrollo y commiteado.

**Playground** — 5 preguntas por sesión. Muestra la respuesta del LLM,
las fuentes consultadas, el trace completo del pipeline (intent detectado,
fuentes activadas, guardia de entrada/relevancia/salida, chunks por fuente,
proyecto activo, turnos de historial) y el primer chunk recuperado expandible.

**Métricas** — scores RAGAS por pregunta con barras coloreadas, chunk counts por fuente.

**Arquitectura** — flujo paso a paso de una query con parámetros reales.

**Stack** — tecnologías con versiones exactas.

---

## Decisiones técnicas

**Agentes de guardia en vez de keywords puras:** el sistema de reglas por
keywords original (`"ia"` matcheando `"noticias"`, `"rol"` matcheando
`"desarrollar"`) solo podía bloquear, nunca reencauzar. Se reemplazó por dos
agentes — entrada y salida — que razonan semánticamente y pueden generar una
respuesta natural en vez de un mensaje de error fijo.

**Defensa en profundidad, no reemplazo total:** la guardia de ruido por
keywords se mantiene como primera línea, incondicional, antes de llamar a
cualquier agente. Un bug real de integración la había dejado escondida
dentro del fallback — solo corría si el agente fallaba — y eso dejaba pasar
injection sin filtrar cuando el agente clasificaba mal. Corregido: nunca
depende de si el agente está disponible.

**Reintento de formato en el agente de salida:** un modelo 8B local no
siempre devuelve JSON válido en su propio veredicto, aunque el contenido de
la evaluación sea correcto. Sin un reintento acotado (2 intentos, solo por
formato, no por contenido), se perdían respuestas buenas por un problema de
parseo, no de fondo.

**Historial filtrado antes de llegar al agente de entrada:** los turnos
bloqueados (con el mensaje fijo rotativo como respuesta) se excluyen del
historial que ve el agente — si no, terminaba imitando sus propios rechazos
anteriores en vez de generar un reencauce nuevo.

**ChromaDB en contenedor separado:** los datos vectoriales sobreviven independientemente
del ciclo de vida de la API. Con ChromaDB embedded, un rebuild borra la knowledge base.

**nomic-embed-text via Ollama:** embeddings locales sin costo ni dependencia externa.
274 MB, corre en CPU en producción (VPS sin GPU).

**InferenceClient directo:** `ChatHuggingFace` intenta descargar el tokenizador
del modelo gated y falla con 403. `InferenceClient` llama solo al endpoint de
inferencia sin descargar nada localmente.

**RAGAS no va a producción:** +2GB de dependencias para métricas que se generan
en desarrollo. Las métricas se cachean en `eval_results.json` y se commitean.

**HTMX para el dashboard:** un solo stack Python. La lógica de interacción
vive en el servidor, sin JavaScript propio. FastAPI devuelve fragmentos HTML
que HTMX inserta en la página.

---

## Stack completo

- Python 3.11 + FastAPI 0.115 + Uvicorn
- LangChain 0.3 + langchain-chroma 0.2 + langchain-ollama 0.2
- ChromaDB 0.6.3 (contenedor separado con volumen persistente)
- nomic-embed-text via Ollama 0.6.8 (embeddings locales)
- Llama 3.1 8B via HuggingFace Inference API / Novita (producción)
- llama3.1:8b via Ollama + GTX 1070 (desarrollo)
- Jinja2 3.1 + HTMX 1.9 (dashboard)
- slowapi (rate limiting: 20/min en /ask, 5/día en /playground)
- pytest 8.3 + RAGAS 0.2.15 (testing y evaluación)
- Docker Compose (3 contenedores) + Nginx + Let's Encrypt
- VPS Donweb — 4GB RAM, Ubuntu 24
- `app/agents/` — agentes de entrada y salida, mismo LLM y mismo switch
  `MODEL_PROVIDER` que el generador, sin dependencias nuevas