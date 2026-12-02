"""Agente Analista: compara cada cita propia nueva con citas propias parecidas de OTROS papers y decide si coinciden
o se contradicen (Tev1 4B, entrenado con MultiNLI).

Diálogo con el Curador: si la primera lectura dice "coincide" o "contradice" con una confianza dentro de la zona
de duda (`analyst.dialogue_zone`), antes de marcarlo le pide al Curador más frases del otro paper sobre ese punto y
vuelve a decidir con ese contexto (puede confirmar o descartar). La zona se eligió con eval/run_eval.py.

Se probó una cascada 0.8B -> 4B y rendía la mitad: el 0.8B se equivoca con confianza alta y casi nunca deriva al
4B (ver eval/run_eval.py)."""
import logging
from collections.abc import Callable

import numpy as np

from .config import settings
from .curator import answer_evidence_request
from .decider import decide
from .prompts import RELATION_CHECK_QUESTION, RELATION_QUESTION
from .rag import embed
from .schemas import Message, Quote, Relation, Summary

log = logging.getLogger(__name__)


def pairs_to_compare(new: list[Quote], pool: list[Quote], vecs: np.ndarray, min_sim: float, max_pairs: int):
    """Para cada cita nueva, las citas de otros papers más parecidas (coseno >= min_sim, como mucho max_pairs)."""
    pos = {id(q): i for i, q in enumerate(pool)}
    for q in new:
        sims = vecs @ vecs[pos[id(q)]]
        ranked = [j for j in np.argsort(-sims) if pool[j].paper_id != q.paper_id and sims[j] >= min_sim]
        for j in ranked[:max_pairs]:
            yield q, pool[j]


def judge(a: str, b: str, evidence: list[str] | None = None) -> tuple[str, float]:
    """Relación entre a y b; con `evidence` (más frases del paper de b) usa la pregunta de verificación."""
    if evidence is None:
        state, question = {"sentence_a": a, "sentence_b": b}, RELATION_QUESTION
    else:
        state, question = {"sentence_a": a, "sentence_b": b, "more_from_paper_b": evidence}, RELATION_CHECK_QUESTION
    ans = decide(settings()["model"], state, {"relation": question})["relation"]
    return ans["choice"], ans["probabilities"][ans["choice"]]


def decide_relation(a: str, b: str, ask_evidence: Callable[[str], list[str]] | None) -> dict:
    """Primera lectura y, si parece haber relación pero con una confianza dentro de `dialogue_zone`, verificación
    con evidencia pedida al Curador. Devuelve {"primera", "final", "evidencia"}; las decisiones son (relación, p)."""
    first = judge(a, b)
    lo, hi = settings()["analyst"]["dialogue_zone"]
    if first[0] == "no_relacionadas" or ask_evidence is None or not lo <= first[1] < hi:
        return {"primera": first, "final": first, "evidencia": []}
    evidence = ask_evidence(a)
    return {"primera": first, "final": judge(a, b, evidence) if evidence else first, "evidencia": evidence}


def relate(summary: Summary, new: list[Quote], messages: list[Message] | None = None) -> Summary:
    cfg = settings()["analyst"]
    messages = [] if messages is None else messages
    # solo se comparan claims y resultados propios de cada paper, no lo que atribuyen a otros
    pool = [q for q in summary.quotes if q.kind == "propia"]
    new = [q for q in new if q.kind == "propia"]
    if not new or len({q.paper_id for q in pool}) < 2:
        return summary
    vecs = embed([q.text for q in pool])
    st = summary.stats
    for a, b in pairs_to_compare(new, pool, vecs, cfg["min_sim"], cfg["max_pairs"]):

        def ask(point: str, a=a, b=b) -> list[str]:
            request = Message(sender="analista", receiver="curador", kind="pedido_evidencia", paper_id=b.paper_id,
                              content={"sobre": point, "excluir": b.text,
                                       "motivo": f"posible relación entre {a.cite_as} y {b.cite_as}"})
            messages.append(request)
            st["pedidos_evidencia"] = st.get("pedidos_evidencia", 0) + 1
            return answer_evidence_request(request, messages)

        result = decide_relation(a.text, b.text, ask)
        (rel1, p1), (relation, p) = result["primera"], result["final"]
        st["comparaciones"] = st.get("comparaciones", 0) + 1
        if result["evidencia"]:
            changed = rel1 != relation or (p1 >= cfg["min_p"]) != (p >= cfg["min_p"])
            st["decisiones_revisadas"] = st.get("decisiones_revisadas", 0) + changed
            messages.append(Message(sender="analista", receiver="curador", kind="decision", paper_id=b.paper_id,
                                    content={"a": a.text, "b": b.text, "primera": [rel1, round(p1, 3)],
                                             "final": [relation, round(p, 3)], "cambio": changed}))
        if relation == "no_relacionadas" or p < cfg["min_p"]:
            continue
        ev = result["evidencia"]
        a.relations.append(Relation(paper_id=b.paper_id, idx=b.idx, cite_as=b.cite_as, relation=relation,
                                    p=round(p, 3), evidence=ev))
        b.relations.append(Relation(paper_id=a.paper_id, idx=a.idx, cite_as=a.cite_as, relation=relation,
                                    p=round(p, 3), evidence=ev))
        key = "coincidencias" if relation == "coincide" else "contradicciones"
        st[key] = st.get(key, 0) + 1
    log.info("Analista: %s", st)
    return summary
