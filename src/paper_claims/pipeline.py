"""Orquestación: PDF -> parsing -> seguridad -> clasificación por reglas -> Curador -> Analista."""
import logging
import time

from . import decider, projects, storage
from .analyst import relate
from .classifier import classify
from .curator import curate, render
from .parsing import grobid_tei, paper_meta, parse_fallback, parse_tei
from .schemas import ParsedPaper
from .security import flag_sentences, hidden_text, validate_pdf

log = logging.getLogger(__name__)
# Subir cuando cambie el parsing o las reglas: los papers con otra versión en processed/ se re-analizan
# (reusando el XML de GROBID guardado, así que no se vuelve a leer el PDF).
ANALYSIS_VERSION = 4


def _usage_since(before: dict) -> dict:
    return {k: decider.USAGE[k] - before[k] for k in decider.USAGE}


def analyze(pdf_path: str) -> ParsedPaper:
    pdf = validate_pdf(pdf_path)
    pid = storage.init_paper(pdf)
    meta = storage.load(pid, "meta.json") or {}
    if meta.get("version") == ANALYSIS_VERSION and (cached := storage.load(pid, "sentences.json")):
        log.info("Cache hit %s", pid)
        return ParsedPaper.model_validate(cached)

    t0, before = time.perf_counter(), dict(decider.USAGE)
    tei_path = storage.paper_dir(pid) / "grobid.tei.xml"
    reused_tei = tei_path.exists()
    if tei := (tei_path.read_text() if reused_tei else grobid_tei(pdf)):
        storage.save(pid, "grobid.tei.xml", tei)
        title, sentences, refs = parse_tei(tei)
        author, year = paper_meta(tei)
        paper = ParsedPaper(paper_id=pid, title=title, first_author=author, year=year,
                            parser="grobid", sentences=sentences, references=refs)
    else:
        title, sentences = parse_fallback(pdf)
        paper = ParsedPaper(paper_id=pid, title=title, parser="fallback", sentences=sentences,
                            warnings=["Sin GROBID: no se detectan secciones ni autor/año y las citas se detectan por regex."])
    t_parse = time.perf_counter() - t0
    # si se reusó el XML guardado, el tiempo de GROBID es el de la primera vez (no el de leer el archivo)
    grobid_s = meta.get("grobid_s", meta.get("parse_s")) if reused_tei else round(t_parse, 2)
    paper.warnings += flag_sentences(paper.sentences, hidden_text(pdf))
    classify(paper)

    storage.save(pid, "sentences.json", paper)
    storage.save(pid, "meta.json", {"version": ANALYSIS_VERSION, "title": paper.title, "cite_as": paper.cite_as,
                                    "first_author": paper.first_author, "year": paper.year, "parser": paper.parser,
                                    "n_sentences": len(paper.sentences), "grobid_s": grobid_s,
                                    "analyze_s": round(time.perf_counter() - t0 + ((grobid_s or 0) if reused_tei else 0), 2),
                                    "analyze_usage": _usage_since(before)})
    storage.save(pid, "report.md", report(paper))
    log.info("Analizado %s (%d oraciones)", pid, len(paper.sentences))
    return paper


def register_paper(slug: str, pdf_path: str) -> str:
    """Valida el PDF y lo anota en el proyecto como pendiente. Devuelve el paper_id."""
    pdf = validate_pdf(pdf_path)
    pid = storage.paper_id_for(pdf)
    projects.add_paper(slug, pid, str(pdf))
    return pid


def process_for_project(slug: str, paper_id: str) -> None:
    """Analiza el paper y actualiza el summary del proyecto. Corre en el worker en segundo plano."""
    projects.update_paper(slug, paper_id, status="procesando")
    try:
        project = projects.load(slug)
        paper = analyze(project.papers[paper_id].pdf_path)
        t0, before = time.perf_counter(), dict(decider.USAGE)
        # un solo worker procesa la cola, así que el summary se actualiza de a un paper por vez
        messages = []
        summary, new = curate(project, paper, projects.load_summary(slug), messages)
        summary = relate(summary, new, messages)
        projects.save_summary(slug, summary, render(project, summary))
        projects.append_messages(slug, messages)
        meta = storage.load(paper_id, "meta.json") or {}
        meta.setdefault("project", {})[slug] = {"s": round(time.perf_counter() - t0, 2), "usage": _usage_since(before)}
        storage.save(paper_id, "meta.json", meta)
        projects.update_paper(slug, paper_id, status="listo")
    except Exception as e:  # el worker no puede morir por un PDF roto; el error queda en project.json
        log.exception("Falló %s en %s", paper_id, slug)
        projects.update_paper(slug, paper_id, status="error", error=str(e))


def report(paper: ParsedPaper) -> str:
    lines = [f"# {paper.title or paper.paper_id}", "", f"{paper.cite_as} · parser: {paper.parser}", ""]
    if paper.warnings:
        lines += ["## Advertencias", *[f"- {w}" for w in paper.warnings], ""]
    names = {"claim_original": "Claims originales", "resultado_propio": "Resultados propios",
             "metodo": "Método", "cita_fondo": "Citas / trabajo previo"}
    for label, name in names.items():
        lines += [f"## {name}", *[f"- [{s.idx}] {s.text}" for s in paper.sentences if s.label == label], ""]
    return "\n".join(lines) + "\n"
