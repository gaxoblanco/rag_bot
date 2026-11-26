"""
app/agents/
------------
Agentes de guardia del pipeline RAG. Ver docs/AGENTE_GUARDIA.md.

    entry.py    — Fase C, simplificado en la Fase G. SOLO clasifica —
                  ¿es del perfil?, proyecto activo, intent. Ya no genera
                  contenido — eso se separó a redirect.py.
    redirect.py — Fase G. Genera el reencauce cuando entry.py decide que
                  la pregunta no es del perfil. Separado en su propio
                  agente para que el prompt esté enfocado 100% en calidad
                  de generación, sin lógica de clasificación compitiendo
                  por la atención del modelo.
    exit.py     — Fase D. Valida la respuesta del generador (tipo=respuesta)
                  contra su contexto. Ya no valida el reencauce — se
                  reemplazó por un chequeo determinista en rag_chain.py
                  (_reencauce_nombra_proyecto) tras varios falsos rechazos.
"""

from app.agents.entry import agente_entrada
from app.agents.redirect import agente_reencauzador
from app.agents.exit import agente_salida

__all__ = ["agente_entrada", "agente_reencauzador", "agente_salida"]