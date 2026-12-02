"""Clasificación de oraciones por reglas (sin modelo): cita / claim original / resultado propio / método.

Orden de las reglas (gana la primera que aplica):
  1. tiene marcador de cita (GROBID o regex)                     -> cita_fondo
  2. está en una sección de métodos                              -> metodo
  3. frase de contribución, objetivo o conclusión propia         -> claim_original
  4. frase de procedimiento ("were randomized", "we used", ...)  -> metodo
  5. sección de resultados, o frase de hallazgo / estadística    -> resultado_propio
  6. sección de discusión/conclusión, o habla en primera persona -> claim_original
  7. resto (enunciados generales, antecedentes sin marcador)     -> cita_fondo
Las frases típicas se ajustaron mirando abstracts de ensayos clínicos (PubMed RCT, split dev). La evaluación
del sistema mide su efecto en ManConCorpus (cuántos claims anotados pasan el filtro del Curador).
"""
import re

from .schemas import ParsedPaper, Sentence

# ponytail: reglas para papers en inglés; la eval (CiteWorth, PubMed RCT, ManConCorpus) dice cuánto se pierde.
SECTION_METHODS = re.compile(r"method|material|experimental (procedure|design|setup)|procedure|implementation|"
                             r"data (collection|acquisition|processing)|protocol|patients and|study design", re.I)
SECTION_RESULTS = re.compile(r"result|finding|evaluation|experiment", re.I)
SECTION_DISCUSSION = re.compile(r"discussion|conclusion|summary|outlook|limitation", re.I)
SECTION_INTRO = re.compile(r"introduction|background|motivation|overview", re.I)
SECTION_TYPES = (("methods", SECTION_METHODS), ("results", SECTION_RESULTS),
                 ("discussion", SECTION_DISCUSSION), ("intro", SECTION_INTRO))


def section_type(title: str) -> str:
    """Tipo canónico de una sección por su título: intro / methods / results / discussion, o "" si no se reconoce."""
    return next((name for name, rx in SECTION_TYPES if rx.search(title)), "")

CLAIM = re.compile(
    r"\b(we (propose|hypothesi[sz]e|argue|introduce|present|develop(ed)?|describe a|conclude|suggest|believe|"
    r"show that|demonstrate that|aim(ed)?|sought|investigat(e|ed)|evaluat(e|ed)|assess(ed)?|examin(e|ed)|"
    r"compar(e|ed)|report|tested|explore[d]?)|here,? we|in (this|the present|the current) (study|paper|work|review|article|trial)|"
    r"our (method|approach|framework|model|tool|algorithm|hypothesis|findings|results|data) (suggest|indicate|support|show)|"
    r"this (study|paper|work|trial) (shows|demonstrates|provides|presents|proposes|aim(s|ed)|evaluat(es|ed)|"
    r"investigat(es|ed)|compar(es|ed)|assess(es|ed)|examin(es|ed))|"
    r"(the )?(aim|objective|purpose|goal)s? (of|was|were|is)|to (determine|evaluate|assess|investigate|compare|"
    r"examine|test) (whether|the|if)|in conclusion|in summary|taken together|"
    r"(these|our|the present) (results|data|findings|observations) (suggest|indicate|support|show|demonstrate|confirm|imply)|"
    r"(suggest|indicate)s? that|(is|are|may be|might be|could be) (a )?(safe|effective|useful|feasible|beneficial|"
    r"associated|recommended|warranted)|further (studies|research|trials) (are|is) (needed|required|warranted)|"
    r"support the use|\btherefore\b|(might|may|can|could) (be|help|improve|reduce|serve|provide|offer|prevent)|"
    r"limitations?\b)\b", re.I)
METHOD = re.compile(
    r"\b(we (used|use|performed|applied|collected|computed|trained|sequenced|implemented|ran|filtered|normali[sz]ed|"
    r"selected|downloaded|enrolled|recruited|randomi[sz]ed|measured|analy[sz]ed|conducted|included)|"
    r"(was|were) (randomi[sz]ed|randomly (assigned|allocated)|allocated|assigned|enrolled|recruited|included|"
    r"excluded|used|performed|collected|computed|sequenced|obtained|filtered|normali[sz]ed|measured|calculated|"
    r"assessed|evaluated|analy[sz]ed|administered|treated with|given|followed|recorded|determined|estimated|"
    r"defined|stratified|matched|interviewed|instructed|asked|graded|classified|scored|divided|categori[sz]ed|"
    r"screened|monitored|sampled|exposed|placed|examined|tested)|received|eligible|inclusion criteria|"
    r"\(\s*n\s*=\s*\d+\s*\)|\d+\s?(mg|ml|kg|g|mmol|µg|mcg)\b|"
    r"(primary|secondary) (outcome|end ?point)s? (was|were|included)|outcome measures?|"
    r"randomi[sz]ed,? (double|single|placebo|controlled)|double-blind|was conducted|were conducted)\b", re.I)
RESULT = re.compile(
    r"(\bp\s*[<=>≤]\s*0?\.\d|\d+(\.\d+)?\s?%|\b(95|99)\s?% ?ci\b|\bci\b|\bsignificant(ly)?\b|\b\d+(\.\d+)?-fold\b|"
    r"\b(odds|hazard|risk) ratio\b|\b(or|hr|rr)\s*[=:]|\bvs\.?\b|\bversus\b|\bcompared (with|to)\b|"
    r"\b(outperform\w*|increased|decreased|improved|reduced|enriched|correlated|was associated|were associated|"
    r"did not|was not|were not|differ(ed)?|resulted in|achieved|had (a )?(higher|lower|greater|smaller)|"
    r"was (higher|lower|greater|smaller|similar)|were (higher|lower|greater|smaller|similar)|showed|revealed|"
    r"observed|occurred|remained)\b|\bwe (found|observed|detected|identified|recovered|obtained)\b)", re.I)
FIRST_PERSON = re.compile(r"\b(we|our|us)\b", re.I)


def label_sentence(s: Sentence) -> tuple[str, str]:
    """(etiqueta, regla que la decidió)."""
    sec, text = s.section_type or section_type(s.section), s.text
    if s.ref_ids:
        return "cita_fondo", "marcador"
    if sec == "methods":
        return "metodo", "seccion_metodos"
    if CLAIM.search(text):
        return "claim_original", "frase_contribucion"
    if METHOD.search(text):
        return "metodo", "frase_procedimiento"
    if sec == "results" or RESULT.search(text):
        return "resultado_propio", "seccion_resultados" if sec == "results" else "frase_resultado"
    if sec == "discussion" or FIRST_PERSON.search(text):
        return "claim_original", "seccion_discusion" if sec == "discussion" else "primera_persona"
    return "cita_fondo", "antecedente_sin_marcador"


def classify(paper: ParsedPaper) -> ParsedPaper:
    for s in paper.sentences:
        if not s.flagged:
            s.label, s.rule = label_sentence(s)
    return paper
