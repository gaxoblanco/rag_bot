# job_agent — Agente de matching laboral con LangGraph
## Categoría: proyecto_detalle
## Período: Abril 2026 — Presente (en desarrollo activo)
## GitHub: https://github.com/gaxoblanco/job_agent

Sistema de matching laboral que analiza ofertas de trabajo contra el perfil
propio — CV y decide si vale la pena postularse,
por qué, y cómo escribir la carta. Construido con Python, LangGraph 0.3, LangChain 0.3,
ChromaDB 0.6.3 y llama3.1:8b via HuggingFace Inference API. Corre en Docker con
NVIDIA GPU en desarrollo. 75 tests unitarios y de integración con LLM-as-a-judge.
Dashboard web en localhost con historial de análisis, desglose de ofertas y carta
con firma HTML lista para pegar en Gmail.

Preguntas frecuentes: qué es el job_agent, cómo funciona el agente de matching,
cómo evaluás ofertas de trabajo, cómo construiste el agente, qué es LangGraph,
qué es RAG, cómo funciona el sistema de scoring, cómo generás la carta de motivación,
qué diferencia hay entre el agente y un prompt, job agent, agente laboral,
matching de CV, cómo usás IA para buscar trabajo, cuándo usar un agente vs un prompt,
qué aprendiste construyendo este agente, limitaciones de los modelos 8B.

---

## Por qué existe

Mientras buscaba trabajo, evaluaba ofertas manualmente: abrir la oferta,
leer los requisitos, muchas veces muy largos, y comparar contra el CV, 
decidir si vale la pena, escribir una carta. 
Ademas, en muchas ofertas, solia encontrar como factor comun la experiencia con Agentes,
entonces se me ocurrio crear uno que me ayudace con este proceso.

El job_agent automatiza ese proceso. No reemplaza el criterio humano — lo
acelera. El agente hace el trabajo aburrido (cruzar stack requerido contra CV,
detectar gaps, calcular score) para que el tiempo se gaste en lo que importa:
decidir si aplicar y personalizar la carta antes de enviarla.

El segundo objetivo fue técnico: aprender LangGraph construyendo algo útil,
no un tutorial. En el fondo pensaba que esto lo podria resolver con un prompt,
que era como venia trabajando, pero la oportunidad de poner en practica,
lo que uno sabe no tiene precio. 

---

## Cómo funciona

El agente tiene cinco nodos conectados en un grafo con aristas condicionales:

**parse_oferta** — el LLM extrae del texto de la oferta: rol, empresa, sector,
nivel requerido, stack requerido, stack deseable, beneficios y modalidad.
Idioma inválido defaultea a español.

**evaluar_match** — el nodo más complejo. Hace retrieval multi-query en ChromaDB
(tres queries dirigidas: stack core, producción/deployment, área técnica detectada
dinámicamente). Construye una lista de skills confirmadas del candidato como
pre-filtro anti-alucinación. Llama al LLM con un chain-of-thought de 4 pasos:
leer perfil → leer oferta → cruzar con evidencia literal → validar que ningún
match fue inferido de la oferta. Devuelve score 0–100, matches completos,
matches parciales, gaps y excesos.

**decidir** — sin LLM. Compara score contra MIN=60 y MAX=90 con lógica pura.
Fuera de rubro tiene prioridad sobre el score. Cuatro rutas posibles: match,
gaps, over_qualification, fuera_de_rubro.

**buscar_empresa** — DuckDuckGo + Tavily fallback. Si falla, no es error fatal.

**generar_carta / explicar_gaps / explicar_over_qual / explicar_fuera_de_rubro**
— uno de los cuatro se ejecuta según la ruta. La carta tiene máximo 150 palabras,
cita proyectos reales con nombres exactos, y genera dos versiones: texto plano
para el CLI y HTML con firma para el dashboard.

---

## La decisión de diseño que más importa

**El nodo decidir no usa LLM.**

Gastar tokens para comparar un número entero contra dos umbrales es un antipatrón.
LangGraph permite definir aristas condicionales con funciones Python puras —
eso es exactamente para lo que fue diseñado. El score es un entero. MIN y MAX
son constantes. La comparación es determinística y gratuita.

Esta distinción — qué le corresponde al LLM y qué le corresponde al código —
es la diferencia entre un agente bien diseñado y uno que gasta tokens en todo.

---

## El problema más difícil: matching por nivel, no por keywords

La primera versión del agente hacía matching léxico. Veía "Docker" en la oferta,
veía "Docker" en el CV, y los conectaba como match. El problema: "usé Docker
en un proyecto personal" no es equivalente a "5 años de experiencia en arquitectura
con Docker en producción empresarial".

La solución fue reestructurar el prompt en 4 pasos explícitos y construir
una lista de skills confirmadas del candidato en Python — extraídas de los
chunks recuperados — que se pasa al LLM como fuente de verdad. El LLM no puede
matchear una skill que no está en esa lista, aunque aparezca en la oferta.

Antes de ese fix, el agente listaba "gRPC" como match para una oferta de EPAM
cuando gRPC no aparece en ningún chunk del CV. Después del fix, lo clasifica
correctamente como gap.

---

## RAG con tres fuentes

ChromaDB tiene 51 chunks de tres fuentes:

- **CV** (~40 chunks) — experiencia, proyectos, skills técnicas
- **GitHub** (~6 chunks) — READMEs de repos pinneados
- **HuggingFace** (~4 chunks) — spaces publicados
- **Resumen de experiencia** (1 chunk) — años calculados dinámicamente

El chunk de resumen es el más interesante: `ingest.py` extrae las fechas del
texto del CV con regex, calcula el delta contra hoy, y escribe "Gastón Blanco
tiene aproximadamente X años y Y meses de experiencia profesional documentada
(desde [fecha más antigua] hasta [hoy])". Se regenera solo cada vez que corre
la ingesta.

---

## Evaluación con LLM-as-a-judge

Se evaluó el agente con DeepEval primero y se descartó — conflicto irresolvible
entre versiones de LangChain. Se reemplazó con un juez propio usando el SDK de Ollama.

El juez recibe preguntas **binarias** con escala numérica explícita, no preguntas
abiertas. "¿El score 75 está entre 65 y 88? Sí=9-10, No=0-4" en lugar de
"¿Es el score apropiado?". La segunda formulación genera respuestas subjetivas
inconsistentes con un modelo 8B; la primera genera respuestas reproducibles.

75 tests pasando en la suite completa: 56 unitarios con mocks + 13 de integración
con LLM-as-a-judge + 6 tests de carta con la oferta real.

---

## La reflexión más importante del proyecto

**Todo este agente se puede resumir a un system prompt.**

El mismo análisis que hace el agente — score, matches, gaps, carta, detección
de fuera_de_rubro — se puede obtener pegando el CV y la oferta en Claude.ai
con un prompt bien construido. En tests comparativos, Claude Sonnet con el CV
completo en contexto superó al agente local en casi todas las métricas: detectó
más gaps reales, entendió el contexto semántico del rol, generó la carta en el
idioma correcto, e identificó que "Python Developer - AI Trainer" de Anyone AI
es consultoría de evaluación de código para entrenar LLMs — no desarrollo fullstack.

El agente local dio score 85 para esa oferta. Claude Sonnet dio 65 con una
alerta contextual que el agente no podía generar.

Esto no invalida el proyecto. Lo contextualiza:

El valor del job_agent no está en la calidad del análisis individual —
está en el **volumen, la privacidad y la automatización**. Puede analizar
50 ofertas por día sin consumir tokens de una suscripción. 
El historial persiste. Se puede integrar con scripts.

El valor del proyecto como aprendizaje tampoco está en el resultado final —
está en entender por qué los prompts tienen estructura, por qué el retrieval
necesita múltiples queries, por qué el juez necesita preguntas binarias,
por qué el nodo de decisión no debería ser un LLM.

Construir el agente enseñó por qué el prompt funciona.

---

## Repositorio

https://github.com/gaxoblanco/job_agent

---

## Stack completo

- Python 3.11 + FastAPI 0.115
- LangGraph 0.3 + LangChain 0.3
- ChromaDB 0.6.3 (retrieval MMR k=10, fetch_k=40)
- nomic-embed-text via Ollama (embeddings locales, CPU)
- llama3.1:8b via Ollama + GTX 1070 (desarrollo)
- meta-llama/Llama-3.1-8B-Instruct via HuggingFace Inference API
- Docker Compose (4 servicios) + NVIDIA GPU runtime
- pytest 8.3 + Ollama SDK como LLM-as-a-judge