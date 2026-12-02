"""`paper-claims-api --check`: verifica que GROBID y Ollama/Tev1 estén listos antes de procesar papers."""
import logging

import httpx

from .config import settings

MIN_OLLAMA = (0, 35)


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("-")[0].split(".")[:2])


def run_checks() -> list[tuple[bool, str]]:
    cfg = settings()
    results = []

    url = cfg.get("grobid_url")
    try:
        alive = httpx.get(f"{url}/api/isalive", timeout=5).text.strip() == "true"
        results.append((alive, f"GROBID en {url}"))
    except (httpx.HTTPError, TypeError):
        results.append((False, f"GROBID no responde en {url} -> `make up` (sin GROBID se usa el parser de respaldo)"))

    url = cfg["ollama_url"]
    try:
        version = httpx.get(f"{url}/api/version", timeout=5).json()["version"]
        results.append((_version(version) >= MIN_OLLAMA, f"Ollama {version} (mínimo {'.'.join(map(str, MIN_OLLAMA))})"))
        installed = {m["name"] for m in httpx.get(f"{url}/api/tags", timeout=5).json()["models"]}
        for model in [cfg["model"]]:
            results.append((model in installed, f"Modelo {model}" + ("" if model in installed else f" -> `ollama pull {model}`")))
    except httpx.HTTPError:
        results.append((False, f"Ollama no responde en {url} -> `brew services run ollama` o `ollama serve`"))
    return results


def main() -> int:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    results = run_checks()
    for ok, msg in results:
        print(f"[{'ok' if ok else 'FALTA'}] {msg}")
    return 0 if all(ok for ok, _ in results) else 1
