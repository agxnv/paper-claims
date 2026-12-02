"""Modelos de datos (validan todo lo que entra y sale de los agentes)."""
from typing import Literal

from pydantic import BaseModel

Label = Literal["cita_fondo", "claim_original", "resultado_propio", "metodo"]
PaperStatus = Literal["pendiente", "procesando", "listo", "error"]


class Reference(BaseModel):
    ref_id: str
    title: str = ""
    authors: list[str] = []
    year: str = ""
    journal: str = ""
    doi: str = ""
    arxiv: str = ""

    @property
    def cite_as(self) -> str:
        """"Kumar 2014" (o el título si GROBID no sacó autor)."""
        first = self.authors[0] if self.authors else ""
        return " ".join(x for x in (first, self.year) if x) or self.title[:60] or self.ref_id


class Sentence(BaseModel):
    idx: int
    section: str = ""                # título de la sección según GROBID (a menudo el de una subsección)
    section_type: str = ""           # intro / methods / results / discussion (heredado de la sección principal)
    text: str
    ref_ids: list[str] = []          # referencias enlazadas por marcador de cita
    label: Label | None = None
    rule: str = ""                   # regla del clasificador que decidió la etiqueta
    flagged: bool = False            # texto oculto / posible prompt injection


class ParsedPaper(BaseModel):
    paper_id: str
    title: str = ""
    first_author: str = ""
    year: str = ""
    parser: Literal["grobid", "fallback"]
    sentences: list[Sentence]
    references: dict[str, Reference] = {}
    warnings: list[str] = []

    @property
    def cite_as(self) -> str:
        return " ".join(x for x in (self.first_author, self.year) if x) or self.title or self.paper_id


# --- proyectos ---
class PaperEntry(BaseModel):
    pdf_path: str
    status: PaperStatus = "pendiente"
    error: str = ""


class Project(BaseModel):
    slug: str
    name: str
    description: str
    papers: dict[str, PaperEntry] = {}   # clave: paper_id


class Relation(BaseModel):
    paper_id: str
    idx: int
    cite_as: str
    relation: Literal["coincide", "contradice"]
    p: float
    evidence: list[str] = []         # frases extra del otro paper que el Curador le pasó al Analista


class Message(BaseModel):
    """Mensaje entre agentes (queda registrado en projects/<p>/messages.jsonl)."""
    sender: Literal["curador", "analista"]
    receiver: Literal["curador", "analista"]
    kind: Literal["pedido_evidencia", "evidencia", "decision", "reformulacion"]
    paper_id: str = ""
    content: dict = {}


class Quote(BaseModel):
    kind: Literal["propia", "ajena"] = "propia"  # propia: claim/resultado del paper; ajena: lo atribuye a otros
    paper_id: str
    cite_as: str                     # el paper del proyecto de donde sale la frase
    idx: int
    section: str
    label: Label
    text: str
    relevance: float                 # p(relevante) según Tev1
    cited: list[Reference] = []      # solo en ajenas: los trabajos citados en la frase
    relations: list[Relation] = []    # coincidencias / contradicciones con citas de otros papers (Analista)


class PaperInfo(BaseModel):
    title: str = ""
    first_author: str = ""
    year: str = ""
    cite_as: str = ""


class Summary(BaseModel):
    quotes: list[Quote] = []
    curated_papers: list[str] = []
    papers: dict[str, PaperInfo] = {}
    stats: dict[str, int] = {"candidatas": 0, "relevantes": 0, "propias": 0, "ajenas": 0, "redundantes": 0,
                             "comparaciones": 0, "coincidencias": 0, "contradicciones": 0}
