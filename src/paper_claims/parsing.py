"""PDF -> oraciones con marcadores de cita. GROBID si está disponible, si no PyMuPDF + regex."""
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf as fitz
import httpx

from .classifier import section_type
from .config import settings
from .schemas import Reference, Sentence

log = logging.getLogger(__name__)
TEI = {"tei": "http://www.tei-c.org/ns/1.0"}
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"


def grobid_tei(pdf: Path) -> str | None:
    url = settings().get("grobid_url")
    if not url:
        return None
    try:
        with pdf.open("rb") as f:
            r = httpx.post(
                f"{url}/api/processFulltextDocument",
                files={"input": f},
                data={"segmentSentences": "1", "consolidateHeader": "1", "consolidateCitations": "1"},
                timeout=180,
            )
        r.raise_for_status()
        return r.text
    except httpx.HTTPError as e:
        log.warning("GROBID no disponible (%s), uso parser de respaldo", e)
        return None


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def paper_meta(tei: str) -> tuple[str, str]:
    """Primer autor y año del propio paper (para citarlo como "Baran 2019")."""
    src = ET.fromstring(tei).find(".//tei:teiHeader/tei:fileDesc/tei:sourceDesc/tei:biblStruct", TEI)
    if src is None:
        return "", ""
    author = _text(src.find(".//tei:author/tei:persName/tei:surname", TEI))
    date = src.find(".//tei:date[@when]", TEI)
    return author, date.get("when", "")[:4] if date is not None else ""


def parse_tei(tei: str) -> tuple[str, list[Sentence], dict[str, Reference]]:
    root = ET.fromstring(tei)
    # los títulos que GROBID completa con CrossRef pueden traer marcado como "<scp>SPP1</scp>"
    title = re.sub(r"<[^>]+>", "", _text(root.find(".//tei:titleStmt/tei:title", TEI)))

    refs = {}
    for b in root.iterfind(".//tei:listBibl/tei:biblStruct", TEI):
        rid = b.get(XML_ID)
        if not rid:
            continue
        refs[rid] = Reference(
            ref_id=rid,
            title=_text(b.find("tei:analytic/tei:title", TEI)) or _text(b.find("tei:monogr/tei:title", TEI)),
            authors=[_text(a) for a in b.iterfind(".//tei:author/tei:persName/tei:surname", TEI)],
            year=d.get("when", "")[:4] if (d := b.find(".//tei:imprint/tei:date", TEI)) is not None else "",
            journal=_text(b.find("tei:monogr/tei:title[@level='j']", TEI)),
            doi=_text(b.find(".//tei:idno[@type='DOI']", TEI)),
            arxiv=_text(b.find(".//tei:idno[@type='arXiv']", TEI)),
        )

    sentences, current = [], ""
    for div in root.iterfind(".//tei:body/tei:div", TEI):
        section = _text(div.find("tei:head", TEI))
        # GROBID aplana las subsecciones: "Results" -> "MetaCell partitions..." llegan como divs hermanos.
        # El tipo se hereda del último título reconocible hasta que aparezca otro.
        current = section_type(section) or current
        for s in div.iterfind(".//tei:p/tei:s", TEI):
            text = _text(s)
            if not text:
                continue
            # un marcador que GROBID no pudo enlazar a la bibliografía sigue siendo una cita ("?")
            ref_ids = [r.get("target", "").lstrip("#") or "?" for r in s.iterfind(".//tei:ref[@type='bibr']", TEI)]
            sentences.append(Sentence(idx=len(sentences), section=section, section_type=current, text=text,
                                      ref_ids=ref_ids))
    return title, sentences, refs


# --- respaldo sin GROBID ---
# ponytail: regex cubre [12], [3-5], (Smith et al., 2020); estilos raros de cita se pierden -> usar GROBID
CITE = re.compile(
    r"\[\d+(?:\s*[,–-]\s*\d+)*\]"
    r"|\((?:see |e\.g\., )?[A-Z][A-Za-z'\-]+(?: et al\.| and [A-Z][A-Za-z'\-]+)?,? \d{4}[a-z]?(?:; [^)]*)?\)"
)
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def parse_fallback(pdf: Path) -> tuple[str, list[Sentence]]:
    with fitz.open(pdf) as doc:
        title = doc.metadata.get("title", "") or ""
        text = " ".join(page.get_text() for page in doc)
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = " ".join(text.split())
    # la bibliografía no son oraciones del paper
    text = re.split(r"\b(?:References|REFERENCES|Bibliography)\b", text)[0]
    sentences = []
    for chunk in SPLIT.split(text):
        if len(chunk) < 25:
            continue
        markers = CITE.findall(chunk)
        sentences.append(Sentence(idx=len(sentences), text=chunk, ref_ids=markers))
    return title, sentences
