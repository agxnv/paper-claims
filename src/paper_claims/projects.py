"""Proyectos: projects/<slug>/project.json + summary.json + summary.md."""
import json
import re
import threading
from pathlib import Path

from .config import resolve, settings
from .schemas import PaperEntry, Project, Summary

_lock = threading.Lock()  # el worker y los endpoints de la API escriben el mismo project.json


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]


def project_dir(slug: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]*", slug):  # evita path traversal desde el cliente
        raise ValueError(f"Proyecto inválido: {slug}")
    return resolve(settings()["projects_dir"]) / slug


def create(name: str, description: str) -> Project:
    slug = slugify(name)
    if not slug or not description.strip():
        raise ValueError("El proyecto necesita nombre y descripción")
    d = project_dir(slug)
    if (d / "project.json").exists():
        raise ValueError(f"Ya existe el proyecto {slug}")
    d.mkdir(parents=True)
    project = Project(slug=slug, name=name, description=description.strip())
    save(project)
    return project


def load(slug: str) -> Project:
    path = project_dir(slug) / "project.json"
    if not path.exists():
        raise FileNotFoundError(f"No existe el proyecto {slug}")
    return Project.model_validate_json(path.read_text())


def save(project: Project) -> None:
    (project_dir(project.slug) / "project.json").write_text(project.model_dump_json(indent=2))


def add_paper(slug: str, paper_id: str, pdf_path: str) -> None:
    with _lock:
        project = load(slug)
        project.papers[paper_id] = PaperEntry(pdf_path=pdf_path)
        save(project)


def update_paper(slug: str, paper_id: str, **fields) -> None:
    with _lock:
        project = load(slug)
        entry = project.papers[paper_id]
        for k, v in fields.items():
            setattr(entry, k, v)
        save(project)


def load_summary(slug: str) -> Summary:
    path = project_dir(slug) / "summary.json"
    return Summary.model_validate_json(path.read_text()) if path.exists() else Summary()


def save_summary(slug: str, summary: Summary, markdown: str) -> None:
    d = project_dir(slug)
    (d / "summary.json").write_text(summary.model_dump_json(indent=2))
    (d / "summary.md").write_text(markdown)


def append_messages(slug: str, messages: list) -> None:
    """Registro del diálogo entre agentes: una línea JSON por mensaje."""
    if messages:
        with (project_dir(slug) / "messages.jsonl").open("a") as f:
            f.writelines(m.model_dump_json() + "\n" for m in messages)


def load_messages(slug: str) -> list[dict]:
    path = project_dir(slug) / "messages.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def list_all() -> list[dict]:
    root = resolve(settings()["projects_dir"])
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir()):
        if (d / "project.json").exists():
            p = load(d.name)
            out.append({"slug": p.slug, "name": p.name, "description": p.description,
                        "papers": {pid: e.status for pid, e in p.papers.items()}})
    return out
