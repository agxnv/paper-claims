"""Carpeta por paper procesado: processed/<slug>_<hash8>/ (también funciona como cache)."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from pydantic import BaseModel

from .config import resolve, settings


def out_root() -> Path:
    root = resolve(settings()["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    return root


def paper_id_for(pdf: Path) -> str:
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()[:8]
    slug = re.sub(r"[^a-z0-9]+", "-", pdf.stem.lower()).strip("-")[:40] or "paper"
    return f"{slug}_{digest}"


def paper_dir(paper_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9\-]+_[0-9a-f]{8}", paper_id):  # evita path traversal desde el cliente
        raise ValueError(f"paper_id inválido: {paper_id}")
    return out_root() / paper_id


def init_paper(pdf: Path) -> str:
    pid = paper_id_for(pdf)
    d = paper_dir(pid)
    d.mkdir(exist_ok=True)
    if not (d / "original.pdf").exists():
        shutil.copy(pdf, d / "original.pdf")
    return pid


def save(paper_id: str, name: str, data: BaseModel | list | dict | str) -> Path:
    path = paper_dir(paper_id) / name
    if isinstance(data, str):
        path.write_text(data)
    elif isinstance(data, BaseModel):
        path.write_text(data.model_dump_json(indent=2))
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=lambda o: o.model_dump()))
    return path


def load(paper_id: str, name: str):
    path = paper_dir(paper_id) / name
    return json.loads(path.read_text()) if path.exists() else None


def list_processed() -> list[dict]:
    out = []
    for d in sorted(out_root().iterdir()):
        if d.is_dir():
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            out.append({"paper_id": d.name, "title": meta.get("title", ""),
                        "verified": (d / "verification.json").exists()})
    return out
