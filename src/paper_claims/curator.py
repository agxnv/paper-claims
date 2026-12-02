"""Agente Curador: elige las frases relevantes de cada paper (propias y ajenas) y arma el summary por paper."""
import logging

import numpy as np

from . import storage
from .config import settings
from .decider import decide
from .prompts import RELEVANCE_QUESTION
from .rag import Chunk, Index, embed
from .schemas import Message, PaperInfo, ParsedPaper, Project, Quote, Reference, Summary

log = logging.getLogger(__name__)
CURATED_LABELS = ("claim_original", "resultado_propio")


def is_redundant(vec: np.ndarray, existing: np.ndarray | None, threshold: float) -> bool:
    return existing is not None and len(existing) > 0 and float((existing @ vec).max()) >= threshold


def relevance(description: str, text: str) -> float:
    return decide(settings()["model"], {"project": description, "sentence": text},
                  {"relevant": RELEVANCE_QUESTION})["relevant"]["noul"]


def select(description: str, sents: list[tuple[int, str]], top_k: int, messages: list[Message] | None = None,
           paper_id: str = "", retry: bool = True) -> tuple[list[tuple[int, float]], bool]:
    """Busca (RAG híbrido) y juzga (Tev1) las frases de un paper. Devuelve [(idx, relevancia)] de todas las juzgadas
    y si tuvo que reformular la búsqueda.

    Autoevaluación: si quedan menos de `min_yield` relevantes, reformula la consulta agregando las frases mejor
    puntuadas (retroalimentación de relevancia) y juzga `retry_candidates` frases más que no había visto."""
    cfg = settings()["curator"]
    if not sents:
        return [], False
    texts = dict(sents)
    index = Index()
    index.add([Chunk(paper_id, t, i) for i, t in sents])
    judged = {c.loc: relevance(description, c.text) for c, _ in index.search(description, top_k=top_k)}
    accepted = sum(p >= cfg["min_relevance"] for p in judged.values())
    reformulated = retry and accepted < cfg["min_yield"] and len(judged) < len(sents)
    if reformulated:
        best = sorted(judged, key=judged.get, reverse=True)[:2]
        query = " ".join([description] + [texts[i] for i in best])
        if messages is not None:
            messages.append(Message(sender="curador", receiver="curador", kind="reformulacion", paper_id=paper_id,
                                    content={"motivo": f"solo {accepted} frases relevantes de {len(judged)} juzgadas",
                                             "nueva_consulta": query}))
        extra = [c for c, _ in index.search(query, top_k=top_k + cfg["retry_candidates"]) if c.loc not in judged]
        for c in extra[:cfg["retry_candidates"]]:
            judged[c.loc] = relevance(description, c.text)
    return list(judged.items()), reformulated


def find_evidence(sents: list[str], query: str, k: int) -> list[str]:
    """Las k frases de un paper más relacionadas con `query` (RAG híbrido + rerank)."""
    if not sents:
        return []
    index = Index()
    index.add([Chunk("", t, i) for i, t in enumerate(sents)])
    return [c.text for c, _ in index.search(query, top_k=k)]


def answer_evidence_request(request: Message, messages: list[Message]) -> list[str]:
    """El Curador atiende un pedido del Analista: busca en el paper pedido más frases sobre el punto en discusión."""
    data = storage.load(request.paper_id, "sentences.json")
    paper = ParsedPaper.model_validate(data) if data else None
    exclude = request.content.get("excluir", "")
    sents = [s.text for s in paper.sentences if not s.flagged and s.text != exclude] if paper else []
    found = find_evidence(sents, request.content["sobre"], settings()["analyst"]["evidence_k"])
    messages.append(Message(sender="curador", receiver="analista", kind="evidencia", paper_id=request.paper_id,
                            content={"frases": found}))
    return found


def curate(project: Project, paper: ParsedPaper, summary: Summary,
           messages: list[Message] | None = None) -> tuple[Summary, list[Quote]]:
    """Agrega al summary las citas relevantes del paper, separadas en propias (claims y resultados de los autores)
    y ajenas (frases que atribuyen algo a trabajos citados, con su referencia). Devuelve también las nuevas."""
    cfg = settings()["curator"]
    if paper.paper_id in summary.curated_papers:
        return summary, []
    summary.papers[paper.paper_id] = PaperInfo(title=paper.title, first_author=paper.first_author, year=paper.year,
                                               cite_as=paper.cite_as)
    pools = {
        "propia": ([s for s in paper.sentences if s.label in CURATED_LABELS and not s.flagged], cfg["candidates"]),
        # solo frases con un marcador enlazado a la bibliografía: sin eso no se sabe a quién se atribuye
        "ajena": ([s for s in paper.sentences if not s.flagged and any(r in paper.references for r in s.ref_ids)],
                  cfg["candidates_ajenas"]),
    }
    existing = embed([q.text for q in summary.quotes]) if summary.quotes else None
    new = []
    for kind, (sents, top_k) in pools.items():
        by_idx = {s.idx: s for s in sents}
        summary.stats["candidatas"] = summary.stats.get("candidatas", 0) + len(sents)
        judged, reformulated = select(project.description, [(s.idx, s.text) for s in sents], top_k, messages,
                                      paper.paper_id)
        summary.stats["reformulaciones"] = summary.stats.get("reformulaciones", 0) + reformulated
        for idx, rel in sorted(judged, key=lambda x: -x[1]):
            if rel < cfg["min_relevance"]:
                continue
            s = by_idx[idx]
            vec = embed([s.text])[0]
            if is_redundant(vec, existing, cfg["dedup"]):
                summary.stats["redundantes"] = summary.stats.get("redundantes", 0) + 1
                continue
            cited = [paper.references[r] for r in dict.fromkeys(s.ref_ids) if r in paper.references]
            quote = Quote(kind=kind, paper_id=paper.paper_id, cite_as=paper.cite_as, idx=s.idx, section=s.section,
                          label=s.label, text=s.text, relevance=round(rel, 3),
                          cited=cited if kind == "ajena" else [])
            new.append(quote)
            summary.quotes.append(quote)
            existing = vec[None] if existing is None else np.vstack([existing, vec])
            for key in ("relevantes", "propias" if kind == "propia" else "ajenas"):
                summary.stats[key] = summary.stats.get(key, 0) + 1

    summary.curated_papers.append(paper.paper_id)
    log.info("Curado %s en %s: %s", paper.paper_id, project.slug, summary.stats)
    return summary, new


def _text_of(summary: Summary, r) -> str:
    q = next((q for q in summary.quotes if q.paper_id == r.paper_id and q.idx == r.idx), None)
    return "" if q is None else q.text if len(q.text) <= 120 else q.text[:117] + "..."


def _reference(ref: Reference) -> str:
    """Kumar 2014, *Nature*, [doi:10.1038/...](https://doi.org/...)"""
    parts = [ref.cite_as]
    if ref.journal:
        parts.append(f"*{ref.journal}*")
    parts.append(f"[doi:{ref.doi}](https://doi.org/{ref.doi})" if ref.doi else "sin DOI")
    return ", ".join(parts)


def render(project: Project, summary: Summary) -> str:
    st = summary.stats
    lines = [f"# {project.name}", "", f"_{project.description}_", "",
             f"{len(summary.curated_papers)} papers · {st.get('relevantes', 0)} citas "
             f"({st.get('propias', 0)} propias, {st.get('ajenas', 0)} ajenas) · "
             f"{st.get('redundantes', 0)} redundancias evitadas · {st.get('coincidencias', 0)} coincidencias · "
             f"{st.get('contradicciones', 0)} contradicciones", ""]
    for pid, info in summary.papers.items():
        title = f" — {info.title}" if info.title else ""
        lines += [f"## {info.cite_as}{title}", ""]
        for kind, header in (("propia", "**Propias** (claims y resultados de los autores)"),
                             ("ajena", "**Ajenas** (lo que el paper atribuye a otros trabajos)")):
            quotes = sorted((q for q in summary.quotes if q.paper_id == pid and q.kind == kind), key=lambda q: -q.relevance)
            if not quotes:
                continue
            lines += [header, ""]
            for q in quotes:
                where = f"{q.section} · " if q.section else ""
                lines.append(f'> "{q.text}" — {where}relevancia {q.relevance:.2f}')
                for ref in q.cited[:5]:
                    lines.append(f"> ↳ {_reference(ref)}")
                if len(q.cited) > 5:
                    lines.append(f"> ↳ y {len(q.cited) - 5} referencias más")
                for r in q.relations:
                    lines.append(f"> ↳ **{r.relation}** con {r.cite_as} (p={r.p:.2f}): \"{_text_of(summary, r)}\"")
                lines.append(">")
            lines[-1] = ""
    return "\n".join(lines)
