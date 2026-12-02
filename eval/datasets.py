"""Descarga (con cache en data/external/) y carga de los datasets de evaluación.

- ManConCorpus (Alamri & Stevenson 2016, CC BY-NC-SA 2.0 UK): claims de abstracts cardiovasculares agrupados por
  pregunta de revisión sistemática, con postura YS/NO. Se completan los abstracts desde PubMed (E-utilities).
- PubMed Central Open Access: PDFs con su XML JATS oficial (citas y secciones marcadas por la editorial),
  para evaluar la lectura del PDF con GROBID.
Las licencias son no comerciales: los datos no se suben al repositorio, se bajan con este script.
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1] / "data" / "external"
MANCON_URL = "http://staffwww.dcs.shef.ac.uk/people/M.Stevenson/resources/bio_contradictions/corpus.xml"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", url, follow_redirects=True, timeout=300) as r:
            r.raise_for_status()
            with path.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    return path


# ---------- ManConCorpus ----------
def _pubmed_abstracts(pmids: list[str]) -> dict[str, str]:
    cache = ROOT / "manconcorpus" / "abstracts.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for i in range(0, len(pmids), 100):
        r = httpx.post(EFETCH, data={"db": "pubmed", "id": ",".join(pmids[i:i + 100]), "retmode": "xml",
                                     "rettype": "abstract"}, timeout=120)
        r.raise_for_status()
        for art in ET.fromstring(r.text).iterfind(".//PubmedArticle"):
            pmid = art.findtext(".//PMID")
            parts = ["".join(a.itertext()) for a in art.iterfind(".//Abstract/AbstractText")]
            out[pmid] = " ".join(" ".join(parts).split())
    cache.write_text(json.dumps(out))
    return out


SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def mancon() -> list[dict]:
    """Una entrada por revisión: {question, papers: {pmid: [oraciones]}, gold: {pmid: (idx, stance)}}.
    gold marca qué oración de cada abstract es el claim anotado (se ubica por coincidencia de texto)."""
    root = ET.parse(_download(MANCON_URL, ROOT / "manconcorpus" / "corpus.xml")).getroot()
    claims = [(rev.get("REVIEW_PMID"), c) for rev in root.iterfind("REVIEW") for c in rev.iterfind("CLAIM")]
    # "hyper_Arginine supplementation ..._ A systematic review" -> "Arginine supplementation ...: A systematic review"
    titles = {rev.get("REVIEW_PMID"): rev.get("REVIEW_TITLE", "").split("_", 1)[-1].replace("_", ":")
              for rev in root.iterfind("REVIEW")}
    abstracts = _pubmed_abstracts(sorted({c.get("PMID") for _, c in claims}))
    reviews: dict[str, dict] = {}
    for rid, c in claims:
        r = reviews.setdefault(rid, {"review": rid, "question": c.get("QUESTION"), "title": titles[rid],
                                     "papers": {}, "gold": {}})
        pmid, claim = c.get("PMID"), " ".join("".join(c.itertext()).split())
        sents = SPLIT.split(abstracts.get(pmid, "")) or []
        # el claim es una oración del abstract; si no aparece tal cual se agrega (pocos casos, texto editado)
        idx = next((i for i, s in enumerate(sents) if _norm(claim) in _norm(s) or _norm(s) in _norm(claim)), None)
        if idx is None:
            sents.append(claim)
            idx = len(sents) - 1
        r["papers"][pmid] = sents
        r["gold"][pmid] = (idx, c.get("ASSERTION"))
    return list(reviews.values())


# ---------- PubMed Central Open Access (PDF + XML JATS) ----------
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PMC_S3 = "https://pmc-oa-opendata.s3.amazonaws.com"


def pmc_oa(n: int = 12, query: str = '"single-cell RNA-seq"', name: str = "pmc_oa", years: str = "2019 TO 2024",
           distinct_journals: bool = True) -> list[Path]:
    """Carpetas data/external/<name>/<PMCID>/ con paper.pdf y paper.xml (JATS) de n artículos de investigación CC BY.
    La selección queda fija en selection.json. La selección por defecto ("pmc_oa", revistas distintas para variar el
    formato de citas) es la de la evaluación de GROBID; PMC_TAM es la del proyecto de ejemplo."""
    root = ROOT / name
    sel_path = root / "selection.json"
    if sel_path.exists():
        return [root / pmcid for pmcid in json.loads(sel_path.read_text())]
    q = (f'{query} AND OPEN_ACCESS:y AND HAS_PDF:y AND PUB_TYPE:"research-article" AND PUB_YEAR:[{years}] '
         "AND LICENSE:\"cc by\"")
    res = httpx.get(EUROPEPMC, params={"query": q, "format": "json", "resultType": "lite", "pageSize": 100},
                    timeout=60).json()["resultList"]["result"]
    chosen, journals = [], set()
    for r in res:
        pmcid, journal = r.get("pmcid"), r.get("journalTitle")
        if not pmcid or (distinct_journals and journal in journals):
            continue
        meta = httpx.get(f"{PMC_S3}/{pmcid}.1/{pmcid}.1.json", timeout=30)
        if meta.status_code != 200 or not meta.json().get("is_pmc_openaccess"):
            continue
        d = root / pmcid
        _download(f"{PMC_S3}/{pmcid}.1/{pmcid}.1.xml", d / "paper.xml")
        _download(f"{PMC_S3}/{pmcid}.1/{pmcid}.1.pdf", d / "paper.pdf")
        if (d / "paper.pdf").stat().st_size > 25 * 1024 * 1024:  # el sistema rechaza PDFs > 30 MB
            continue
        chosen.append(pmcid)
        journals.add(journal)
        if len(chosen) == n:
            break
    sel_path.write_text(json.dumps(chosen))
    return [root / pmcid for pmcid in chosen]


# Proyecto de ejemplo del informe: macrófagos asociados a tumores en cáncer de mama según scRNA-seq
PMC_TAM = {"n": 15, "name": "pmc_tam_mama", "years": "2019 TO 2025", "distinct_journals": False,
           "query": 'TITLE:macrophage* AND (TITLE:breast OR ABSTRACT:"breast cancer") AND '
                    '(ABSTRACT:"single-cell" OR ABSTRACT:"scRNA-seq" OR TITLE:"single-cell")'}
