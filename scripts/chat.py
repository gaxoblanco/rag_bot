"""
scripts/chat.py
---------------
Chat interactivo para testear el endpoint /ask como si fuera la landing page.
Útil para QA manual — validar respuestas, tono, sources y seguridad.

Uso:
    python scripts/chat.py                        # apunta a localhost:8080
    python scripts/chat.py --url http://servidor:8080
    python scripts/chat.py --url http://servidor:8080 --key MI_API_KEY
    python scripts/chat.py --debug                # arranca con el trace activado
    docker compose -f docker/docker-compose.yml exec -it api python scripts/chat.py --key NXiMH3uVl15myKwG7VTPkzd4hTvWlAZUK6TZ9FTl8dw --url http://localhost:8000
    

Comandos especiales durante el chat:
    /salir    — termina la sesión
    /sources  — muestra las fuentes de la última respuesta
    /tiempo   — muestra el tiempo de la última respuesta
    /debug    — activa/desactiva el trace del pipeline (guardias, agente
                de entrada, reintentos del agente de salida, motivo de
                bloqueo) — pide el modo debug al endpoint /ask
    /reset    — limpia el historial conversacional del servidor. El
                historial vive en el proceso de la API, no en esta sesión
                de chat — sin esto, pruebas consecutivas pueden arrastrar
                contexto de la prueba anterior (incluidos turnos bloqueados,
                que el agente de entrada puede terminar imitando)
    /ayuda    — muestra estos comandos
"""

import sys
import time
import argparse
from pathlib import Path

import requests
from dotenv import load_dotenv
import os

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv(Path(__file__).parent.parent / ".env")

DEFAULT_URL = "http://localhost:8080"
DEFAULT_KEY = os.getenv("GASTON_RAG_API_KEY", "")

# ── Helpers ───────────────────────────────────────────────────────────────────

def separator(char="─", width=60):
    print(char * width)

def print_header(url: str):
    separator("═")
    print("  gaston_rag — Chat de QA")
    print(f"  Endpoint: {url}")
    print("  /ayuda para comandos · /salir para terminar")
    separator("═")
    print()

def print_ayuda():
    print()
    print("  Comandos disponibles:")
    print("  /salir   — termina la sesión")
    print("  /sources — fuentes de la última respuesta")
    print("  /tiempo  — tiempo de la última respuesta")
    print("  /debug   — activa/desactiva el trace del pipeline")
    print("  /reset   — limpia el historial del servidor (próxima pregunta)")
    print("  /ayuda   — muestra esta ayuda")
    print()

def print_trace(trace: dict):
    """Imprime el trace del pipeline de forma legible — pensado para
    diagnosticar por qué una pregunta se bloqueó o se reencauzó."""
    if not trace:
        print("  (sin trace — ¿está /debug activado?)")
        return

    def _check(v):
        return "✓" if v else "✗"

    print("  ── trace ─────────────────────────────────────")
    print(f"  agente de entrada usado : {_check(trace.get('agente_entrada_usado'))}")
    print(f"  intent                  : {trace.get('intent', '—')}")
    print(f"  proyecto activo         : {trace.get('proyecto_activo') or '—'}")
    print(f"  guardia entrada         : {_check(trace.get('guardia_entrada', True))}")
    print(f"  guardia relevancia      : {_check(trace.get('guardia_relevancia', True))}")
    print(f"  guardia salida          : {_check(trace.get('guardia_salida', True))}")
    print(f"  reintentos agente salida: {trace.get('reintentos_salida', 0)}")
    print(f"  bloqueado en            : {trace.get('bloqueado_en') or '—'}")
    if trace.get("motivo_bloqueo"):
        print(f"  motivo del bloqueo      : {trace['motivo_bloqueo']}")
    if trace.get("reencauce_descartado"):
        print(f"  reencauce descartado    : {trace['reencauce_descartado'][:150]}")
    print(f"  fuentes activadas       : {', '.join(trace.get('fuentes_activadas', [])) or '—'}")
    print(f"  chunks recuperados      : {trace.get('chunks_count', 0)}")
    print("  ──────────────────────────────────────────────")


def check_health(url: str) -> bool:
    """Verifica que la API esté corriendo antes de empezar."""
    try:
        r = requests.get(f"{url}/health", timeout=5)
        r.raise_for_status()
        data = r.json()
        print(f"  ✓ API online — versión {data.get('version', '?')}")
        return True
    except requests.exceptions.ConnectionError:
        print(f"  ✗ No se puede conectar a {url}")
        print("    ¿Está corriendo Docker? docker compose up -d")
        return False
    except Exception as e:
        print(f"  ✗ Error al verificar health: {e}")
        return False

def preguntar(url: str, key: str, question: str, debug: bool = False, reset: bool = False) -> dict:
    """Envía una pregunta al endpoint /ask y devuelve el resultado.
    Si debug=True, pide el trace del pipeline. Si reset=True, limpia el
    historial del servidor antes de responder esta pregunta."""
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": key,
    }
    payload = {"question": question, "debug": debug, "reset": reset}

    t_inicio = time.time()
    response = requests.post(f"{url}/ask", json=payload, headers=headers, timeout=30)
    t_total  = time.time() - t_inicio

    if response.status_code == 401:
        raise ValueError("API key inválida — verificar GASTON_RAG_API_KEY en .env")
    if response.status_code == 429:
        raise ValueError("Rate limit alcanzado — esperá un momento")
    response.raise_for_status()

    data = response.json()
    data["_tiempo"] = round(t_total, 2)
    return data

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chat QA para gaston_rag")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL base de la API")
    parser.add_argument("--key", default=DEFAULT_KEY, help="API key (X-API-Key)")
    parser.add_argument("--debug", action="store_true", help="Arranca con el trace del pipeline activado")
    args = parser.parse_args()
    debug_activo = args.debug

    if not args.key:
        print("Error: API key no encontrada.")
        print("Agregá GASTON_RAG_API_KEY al .env o pasala con --key TU_KEY")
        sys.exit(1)

    print_header(args.url)

    # Verificar que la API está corriendo
    if not check_health(args.url):
        sys.exit(1)

    print()
    separator()
    print()

    ultimo_resultado = None
    reset_pendiente  = False  # flag de un solo uso — se consume en la próxima pregunta

    while True:
        try:
            entrada = input("Vos: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Sesión terminada.")
            break

        if not entrada:
            continue

        # Comandos especiales
        if entrada.lower() == "/salir":
            print("\n  Sesión terminada.")
            break

        if entrada.lower() == "/ayuda":
            print_ayuda()
            continue

        if entrada.lower() == "/sources":
            if ultimo_resultado and ultimo_resultado.get("sources"):
                print(f"\n  Fuentes: {', '.join(ultimo_resultado['sources'])}\n")
            else:
                print("\n  Sin fuentes disponibles.\n")
            continue

        if entrada.lower() == "/tiempo":
            if ultimo_resultado:
                print(f"\n  Tiempo de respuesta: {ultimo_resultado.get('_tiempo', '?')}s\n")
            else:
                print("\n  Sin datos aún.\n")
            continue

        if entrada.lower() == "/debug":
            debug_activo = not debug_activo
            estado = "activado" if debug_activo else "desactivado"
            print(f"\n  Debug {estado}.\n")
            continue

        if entrada.lower() == "/reset":
            reset_pendiente = True
            print("\n  Se va a limpiar el historial del servidor con la próxima pregunta.\n")
            continue

        # Pregunta normal
        try:
            resultado = preguntar(args.url, args.key, entrada, debug=debug_activo, reset=reset_pendiente)
            ultimo_resultado = resultado
            if reset_pendiente:
                print("  (historial reseteado)")
                reset_pendiente = False

            print()

            # FIX: antes esto solo mostraba "[BLOQUEADO]" y descartaba
            # resultado['answer'] — pero cuando el agente de entrada
            # reencauza (Fase C), esa respuesta natural viaja en 'answer'
            # aunque blocked=True. Sin verla, no había forma de saber si
            # el reencauce funcionó o si cayó al mensaje fijo de siempre.
            etiquetas = []
            if resultado.get("blocked"):
                etiquetas.append("bloqueado")
            if resultado.get("revision_pendiente"):
                etiquetas.append("revisión pendiente")
            sufijo = f"  [{' · '.join(etiquetas)}]" if etiquetas else ""

            print(f"Gastón: {resultado['answer']}{sufijo}")

            if resultado.get("sources"):
                print(f"\n  [{resultado['_tiempo']}s · fuentes: {', '.join(resultado['sources'])}]")
            else:
                print(f"\n  [{resultado['_tiempo']}s]")

            if debug_activo:
                print()
                print_trace(resultado.get("trace", {}))

            print()

        except ValueError as e:
            print(f"\n  Error: {e}\n")
        except requests.exceptions.Timeout:
            print("\nGastón: No entendí bien la pregunta. ¿Podés reformularla con más detalle?\n")
        except Exception as e:
            print(f"\n  Error inesperado: {e}\n")


if __name__ == "__main__":
    main()