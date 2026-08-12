"""
app/agents/
------------
Agentes de guardia del pipeline RAG. Ver docs/AGENTE_GUARDIA.md.

    entry.py — Fase C. Reencauza off-topic/injection, detecta proyecto
               activo e intent del visitante.
    exit.py  — Fase D. Valida cualquier respuesta en personaje (del
               generador o del reencauce de entry.py) contra su contexto.
"""

from app.agents.entry import agente_entrada
from app.agents.exit import agente_salida

__all__ = ["agente_entrada", "agente_salida"]