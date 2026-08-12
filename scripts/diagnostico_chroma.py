"""
scripts/diagnostico_chroma.py
------------------------------
Uso único — diagnóstico para el bug "0 fuentes encontradas" de
train_skills_guardia.py. Borrar después de resolver, no es parte
del pipeline definitivo.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
from app import config

print("── Config ──────────────────────────────")
print(f"CHROMA_HOST:       {config.CHROMA_HOST}")
print(f"CHROMA_PORT:       {config.CHROMA_PORT}")
print(f"CHROMA_COLLECTION: {config.CHROMA_COLLECTION}")

print("\n── Colecciones existentes en el servidor ─")
cliente = chromadb.HttpClient(host=config.CHROMA_HOST, port=config.CHROMA_PORT)
colecciones = cliente.list_collections()
print(colecciones)

print(f"\n── Intentando abrir '{config.CHROMA_COLLECTION}' ──")
try:
    coleccion = cliente.get_collection(config.CHROMA_COLLECTION)
    print(f"count(): {coleccion.count()}")
    muestra = coleccion.get(limit=3, include=["documents", "metadatas"])
    print(f"Muestra de 3 — documents: {len(muestra['documents'])}, metadatas: {muestra['metadatas']}")
except Exception as e:
    print(f"Error abriendo la colección: {e}")
