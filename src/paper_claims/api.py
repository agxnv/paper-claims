"""API REST (FastAPI). Los papers se procesan en segundo plano, de a uno, en un worker."""
import argparse
import contextlib
import logging
import os
import re
import secrets
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from . import pipeline, projects, storage
from .config import settings, setup_logging
from .schemas import ParsedPaper

audit = logging.getLogger("audit")
# un solo worker: los papers de todos los proyectos se procesan en cola, en segundo plano
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paper-worker")


def resume_pending() -> None:
    """Re-encola papers que quedaron pendientes o a medio procesar si la API se cerró."""
    for p in projects.list_all():
        for pid, status in p["papers"].items():
            if status in ("pendiente", "procesando"):
                worker.submit(pipeline.process_for_project, p["slug"], pid)


@contextlib.asynccontextmanager
async def lifespan(_app):
    setup_logging()
    resume_pending()
    yield


app = FastAPI(title="paper-claims", description="Proyectos con summary de citas textuales de papers científicos.",
              lifespan=lifespan)


@app.middleware("http")
async def bearer_auth(request: Request, call_next):
    if request.url.path not in ("/health", "/docs", "/openapi.json"):
        token = os.environ.get("PAPER_CLAIMS_TOKEN")
        sent = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not token or not secrets.compare_digest(sent, token):
            audit.warning("401 %s %s", request.client.host if request.client else "?", request.url.path)
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.exception_handler(ValueError)
async def bad_request(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(FileNotFoundError)
async def not_found(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=404)


class NewProject(BaseModel):
    name: str
    description: str


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/projects")
def list_projects():
    """Proyectos existentes con el estado de sus papers."""
    return projects.list_all()


@app.post("/projects", status_code=201)
def create_project(body: NewProject):
    """Crea un proyecto. La descripción (1-2 oraciones, en inglés como los papers) es contra lo que se mide
    qué citas de cada paper son relevantes."""
    audit.info("create_project %s", body.name)
    p = projects.create(body.name, body.description)
    return {"project": p.slug}


@app.post("/projects/{project}/papers", status_code=202)
async def add_papers(project: str, files: list[UploadFile] = File(...)):
    """Sube uno o más PDFs al proyecto. Vuelve enseguida: cada paper se analiza y el summary se actualiza en
    segundo plano. El avance se consulta en GET /projects/{project}."""
    uploads = projects.project_dir(project) / "uploads"
    projects.load(project)  # 404 si no existe
    uploads.mkdir(exist_ok=True)
    max_bytes = settings()["security"]["max_pdf_mb"] * 1024 * 1024
    out = []
    for f in files:
        name = re.sub(r"[^\w.\-]+", "_", os.path.basename(f.filename or "paper.pdf"))[:120]
        data = await f.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"{name}: supera {settings()['security']['max_pdf_mb']} MB")
        path = uploads / name
        path.write_bytes(data)
        try:
            paper_id = pipeline.register_paper(project, str(path))  # valida que sea un PDF
        except ValueError:
            path.unlink(missing_ok=True)
            raise
        audit.info("add_paper %s %s %s", project, name, paper_id)
        worker.submit(pipeline.process_for_project, project, paper_id)
        out.append({"file": name, "paper_id": paper_id, "status": "pendiente"})
    return out


@app.get("/projects/{project}")
def project_status(project: str):
    """Estado de cada paper (pendiente, procesando, listo, error) y tamaño del summary."""
    p = projects.load(project)
    s = projects.load_summary(project)
    papers = []
    for pid, e in p.papers.items():
        meta = storage.load(pid, "meta.json") or {}
        papers.append({"paper_id": pid, "file": os.path.basename(e.pdf_path), "cite_as": meta.get("cite_as", ""),
                       "title": meta.get("title", ""), "first_author": meta.get("first_author", ""),
                       "year": meta.get("year", ""), "status": e.status, "error": e.error})
    return {"project": p.slug, "name": p.name, "description": p.description, "papers": papers,
            "summary": {"papers_curados": len(s.curated_papers), **s.stats}}


@app.get("/projects/{project}/summary", response_class=PlainTextResponse)
def get_summary(project: str):
    """Summary en Markdown: por paper, sus citas propias y ajenas relevantes con su puntaje, las referencias citadas
    y las coincidencias
    o contradicciones entre papers. Devuelve lo que haya aunque haya papers todavía en proceso."""
    projects.load(project)
    path = projects.project_dir(project) / "summary.md"
    return path.read_text() if path.exists() else ""


@app.get("/projects/{project}/summary.json")
def get_summary_json(project: str):
    projects.load(project)
    return projects.load_summary(project)


@app.get("/projects/{project}/messages")
def get_messages(project: str):
    """Diálogo entre agentes: pedidos de evidencia del Analista, respuestas del Curador, decisiones revisadas y
    reformulaciones de búsqueda del Curador. Una entrada por mensaje, en orden."""
    projects.load(project)
    return projects.load_messages(project)


@app.get("/papers/{paper_id}/sentences")
def get_sentences(paper_id: str, label: str = ""):
    """Oraciones de un paper ya analizado, con su etiqueta (cita_fondo, claim_original, resultado_propio, metodo),
    la regla que la decidió y, si cita otros trabajos, cuáles (primer autor, año, revista, DOI).
    Filtro opcional por etiqueta."""
    data = storage.load(paper_id, "sentences.json")
    if data is None:
        raise FileNotFoundError(f"No existe el paper {paper_id}")
    paper = ParsedPaper.model_validate(data)  # completa con valores por defecto los campos que falten
    out = []
    for s in paper.sentences:
        if label and s.label != label:
            continue
        row = s.model_dump(include={"idx", "section", "section_type", "label", "rule", "text"})
        row["cited"] = [{"first_author": r.authors[0] if r.authors else "", "year": r.year, "journal": r.journal,
                         "doi": r.doi, "title": r.title}
                        for rid in dict.fromkeys(s.ref_ids) if (r := paper.references.get(rid))]
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description="API de paper-claims")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--check", action="store_true", help="verificar GROBID y Ollama/Tev1 y salir")
    args = ap.parse_args()
    if args.check:
        from . import check
        raise SystemExit(check.main())
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
