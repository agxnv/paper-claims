"""Cliente de Tev1 (modelo de decisión local en Ollama, endpoint /v1/systemone)."""
import logging

import httpx

from .config import settings

log = logging.getLogger(__name__)
USAGE = {"input_tokens": 0, "calls": 0}


def decide(model: str, state: str | dict, questions: dict) -> dict:
    """Hace hasta 64 preguntas sobre el mismo `state` y devuelve las respuestas por nombre."""
    r = httpx.post(f"{settings()['ollama_url']}/v1/systemone",
                   json={"model": model, "state": state, "questions": questions}, timeout=120)
    r.raise_for_status()
    data = r.json()
    USAGE["input_tokens"] += data.get("usage", {}).get("input_tokens", 0)
    USAGE["calls"] += 1
    return data["answers"]
