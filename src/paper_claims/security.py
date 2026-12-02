"""Validación de PDFs y detección de texto oculto / prompt injection."""
import re
from pathlib import Path

import pymupdf as fitz

from .config import settings

INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) instructions|"
    r"you are (an? )?(ai|llm|language model|assistant)|"
    r"(give|write) (a )?positive review|do not highlight any negatives|"
    r"system prompt|</?(system|instructions?)>",
    re.I,
)


class InvalidPDF(ValueError):
    pass


def validate_pdf(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    cfg = settings()["security"]
    if not p.is_file():
        raise InvalidPDF(f"No existe: {p}")
    if p.stat().st_size > cfg["max_pdf_mb"] * 1024 * 1024:
        raise InvalidPDF(f"PDF mayor a {cfg['max_pdf_mb']} MB")
    with p.open("rb") as f:
        if f.read(5) != b"%PDF-":
            raise InvalidPDF("El archivo no es un PDF")
    with fitz.open(p) as doc:
        if doc.page_count > cfg["max_pages"]:
            raise InvalidPDF(f"PDF con más de {cfg['max_pages']} páginas")
    return p


def hidden_text(path: Path) -> list[str]:
    """Spans invisibles para un lector humano: blancos o de tamaño < 1pt."""
    found = []
    with fitz.open(path) as doc:
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        txt = span["text"].strip()
                        if txt and (span["color"] == 0xFFFFFF or span["size"] < 1):
                            found.append(txt)
    return found


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


def flag_sentences(sentences, hidden: list[str]) -> list[str]:
    """Marca oraciones sospechosas (no se mandan al LLM) y devuelve advertencias."""
    warnings = []
    hidden_blob = " ".join(hidden)
    # al leer el PDF, un fragmento oculto suele quedar pegado a texto visible en la misma oración: se excluye toda
    # oración que CONTENGA un fragmento oculto. Solo cuentan fragmentos con 4+ palabras: las editoriales dejan marcas
    # invisibles cortas ("Vol.:(0123456789)", "Research Article") y una instrucción necesita varias palabras.
    fragments = [f for h in hidden if len(re.findall(r"[A-Za-z]{2,}", f := " ".join(h.split()))) >= 4]
    for s in sentences:
        text = " ".join(s.text.split())
        if (looks_like_injection(text) or (len(text) > 20 and text in hidden_blob)
                or any(f in text for f in fragments)):
            s.flagged = True
            warnings.append(f"Oración {s.idx} excluida (texto oculto o posible prompt injection): {s.text[:80]}")
    if hidden:
        warnings.append(f"{len(hidden)} fragmentos de texto oculto en el PDF")
    return warnings
