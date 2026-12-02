"""Figuras para el informe y la presentación, a partir de reports/eval/*.json -> reports/figures/*.png.

    uv run python eval/figures.py

Estilo sobrio: fondo claro, Arial, sin título dentro de la figura (lo pone la diapositiva), ejes recesivos,
etiquetas directas en vez de depender del color. Paleta categórica validada (orden fijo, nunca ciclado).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL, FIG = ROOT / "reports" / "eval", ROOT / "reports" / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validada: dataviz/scripts/validate_palette.js
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef4fc", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})


def load(name: str) -> dict | None:
    path = EVAL / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"-> reports/figures/{name}.png")


def hbars(ax, labels: list[str], values: list[float], color: str = SERIES[0], fmt: str = "{:.2f}", xmax: float = 1.0):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.55, color=color, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.015, yi, fmt.format(v), va="center", color=INK, fontsize=13)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax * 1.12)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# estilos de caja de los diagramas: (relleno, borde)
PIPE, AGENT, IO = ("#eef4fc", SERIES[0]), ("#e8f7f0", SERIES[2]), ("#f3f2ee", INK2)
DROP, KEEP = ("#fdeee7", SERIES[1]), ("#e8f7f0", SERIES[2])


def diagram(w: float, h: float):
    """Lienzo para diagramas de cajas y flechas; devuelve (fig, box, arrow)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")

    def box(x, y, bw, bh, title, body="", style=IO, size=12.5):
        fill, edge = style
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=fill, edgecolor=edge, linewidth=1.6))
        if body:
            ax.text(x + bw / 2, y + bh - 0.28, title, ha="center", va="top", fontsize=size, fontweight="bold", color=INK)
            ax.text(x + bw / 2, y + bh - 0.68, body, ha="center", va="top", fontsize=size - 2.5, color=INK2,
                    linespacing=1.35)
        else:
            ax.text(x + bw / 2, y + bh / 2, title, ha="center", va="center", fontsize=size, fontweight="bold", color=INK)
        return (x, y, bw, bh)

    def arrow(a, b, side_a="r", side_b="l", text="", both=False, color=INK2):
        def pt(bx, side):
            x, y, bw, bh = bx
            return {"r": (x + bw, y + bh / 2), "l": (x, y + bh / 2), "t": (x + bw / 2, y + bh), "b": (x + bw / 2, y)}[side]
        ax.add_patch(FancyArrowPatch(pt(a, side_a), pt(b, side_b), arrowstyle="<|-|>" if both else "-|>",
                                     mutation_scale=14, color=color, linewidth=1.4))
        if text:
            (x1, y1), (x2, y2) = pt(a, side_a), pt(b, side_b)
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", va="bottom", fontsize=9.5, color=INK2)

    return fig, box, arrow


def _architecture(box, arrow, dy: float = 0.0) -> dict:
    """Cajas y flechas del diagrama de arquitectura (lo usan el diagrama del sistema y el de superficie de ataque)."""
    b = {
        "gui": box(0.2, 5.0 + dy, 2.6, 1.2, "GUI (Streamlit)", "proyecto, subir PDFs,\nsummary y diálogo", IO),
        "api": box(3.4, 5.0 + dy, 2.8, 1.2, "API (FastAPI)", "token, validación,\nbackground queue", IO),
        "store": box(6.8, 5.0 + dy, 5.0, 1.2, "Almacenamiento",
                     "processed/ (cache por paper, versionada)\nprojects/ (summary, mensajes, estado)", IO),
        "pdf": box(0.2, 2.9 + dy, 1.7, 1.5, "PDF", "paper\nsubido", IO),
        "grobid": box(2.4, 2.9 + dy, 2.4, 1.5, "GROBID", "oraciones, secciones,\ncitas, autor y año", PIPE),
        "sec": box(5.3, 2.9 + dy, 2.6, 1.5, "Seguridad", "texto oculto e\ninstrucciones\nescondidas", PIPE),
        "rules": box(8.4, 2.9 + dy, 3.4, 1.5, "Clasificación por reglas", "cita / claim propio /\nresultado / método", PIPE),
        "cur": box(4.6, 0.25 + dy, 3.4, 2.15, "Agente Curador", "BM25 + embeddings → RRF\n→ re-ranking (cross-encoder)\n"
                   "→ relevance judge Tev1 4B\n→ self-evaluation: nueva query", AGENT),
        "ana": box(0.2, 0.25 + dy, 3.1, 2.15, "Agente Analista", "coincide / contradice\nentre papers (Tev1 4B)\n"
                   "si duda, pide evidencia\nal Curador", AGENT),
        "summ": box(8.8, 0.25 + dy, 3.0, 2.15, "Summary", "por paper: propias y\najenas con relevancia,\nreferencia y DOI;\n"
                    "coincidencias", IO),
    }
    arrow(b["gui"], b["api"], text="HTTP")
    arrow(b["api"], b["store"])
    arrow(b["pdf"], b["grobid"]); arrow(b["grobid"], b["sec"]); arrow(b["sec"], b["rules"])
    arrow(b["api"], b["pdf"], "b", "t")
    arrow(b["rules"], b["cur"], "b", "t")
    arrow(b["cur"], b["ana"], "l", "r", text="pedidos de\nevidencia", both=True)
    arrow(b["cur"], b["summ"])
    return b


def fig_architecture() -> None:
    """Diagrama de flujo del sistema (para el informe)."""
    fig, box, arrow = diagram(12, 6.4)
    _architecture(box, arrow)
    save(fig, "arquitectura")


ATTACK_RED = "#d0342c"
ATTACK_POINTS = ["API y GUI", "PDFs subidos", "Descripción del proyecto", "Recuperación", "Comunicación entre agentes",
                 "Tev1 (Ollama)", "Salida en la GUI", "Modelos y dependencias", "Datos, cache y logs"]


def _marker(ax, x, y, n, r=0.24, size=12):
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, facecolor=ATTACK_RED, edgecolor=SURFACE, linewidth=2, zorder=6))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=size, fontweight="bold", color="white", zorder=7)


def fig_attack_surface() -> None:
    """Arquitectura con los puntos de la superficie de ataque numerados (análisis OWASP)."""
    dy = 1.25
    fig, box, arrow = diagram(14.9, 7.75)
    ax = fig.axes[0]
    b = _architecture(box, arrow, dy)
    dl = box(12.4, 5.0 + dy, 2.3, 1.2, "Descargas", "modelos de Hugging Face,\nTev1, imagen de GROBID", IO, 11.5)
    tev = box(12.4, 0.25 + dy, 2.3, 2.15, "Tev1 4B", "Ollama local;\nlo llaman el Curador\ny el Analista", ("#fdf6e3", SERIES[3]), 11.5)
    corner = lambda bx: (bx[0] + bx[2], bx[1] + bx[3])  # noqa: E731
    spots = [corner(b["api"]), corner(b["pdf"]), corner(b["gui"]), corner(b["cur"]), ((3.3 + 4.6) / 2, 1.325 + dy - 0.4),
             corner(tev), corner(b["summ"]), corner(dl), corner(b["store"])]
    for n, (x, y) in enumerate(spots, 1):
        _marker(ax, x - 0.05, y - 0.05, n)
    for n, name in enumerate(ATTACK_POINTS, 1):
        col, row = (n - 1) % 5, (n - 1) // 5
        x, y = 0.45 + col * 2.95, 0.85 - row * 0.5
        _marker(ax, x, y, n, r=0.17, size=10)
        ax.text(x + 0.28, y, name, ha="left", va="center", fontsize=11, color=INK)
    save(fig, "superficie_ataque")


def fig_attack_table() -> None:
    """Tabla OWASP: riesgo, mitigación actual y lo pendiente para cada punto de la superficie de ataque."""
    import textwrap
    rows = [
        ("API2 autenticación\nAPI4 consumo sin límite", "Token Bearer (comparación segura), entradas validadas con Pydantic, nombres saneados, audit log",
         "Un solo token, sin HTTPS ni rate limiting", "Parcial"),
        ("LLM01 inyección indirecta\nLLM10 consumo sin límite", "Tipo, ≤ 30 MB y ≤ 80 páginas; texto oculto y patrones de inyección: la oración no llega a Tev1",
         "Instrucción visible con una frase nueva", "Parcial"),
        ("LLM01 inyección directa", "Tev1 solo elige entre opciones fijas; el texto va separado de las instrucciones", "—", "Implementado"),
        ("LLM04 envenenamiento\nLLM08 embeddings", "Índice por paper; summary extractivo, trazable hasta la frase original",
         "Un paper con afirmaciones falsas entra igual", "Parcial"),
        ("LLM01 a través de la evidencia", "Mensajes tipados (Pydantic) en el mismo proceso; la evidencia sale de oraciones ya filtradas", "—", "Implementado"),
        ("LLM06 agencia excesiva\nLLM10 consumo sin límite", "Sin herramientas que actúen; llamadas acotadas por paper; un solo worker", "—", "Implementado"),
        ("LLM05 manejo de la salida", "Respuestas de Tev1 validadas; el summary solo tiene texto de los papers",
         "Escapar el Markdown de los PDFs (links e imágenes)", "Pendiente"),
        ("LLM03 cadena de suministro", "Dependencias fijadas (uv.lock), imagen de GROBID 0.8.1", "Fijar la versión de los modelos (Hugging Face y Ollama)", "Parcial"),
        ("LLM02 divulgación de información", "Todo corre en local, sin servicios externos; .env fuera del repo",
         "Sin aislamiento entre proyectos ni usuarios", "Parcial"),
    ]
    state = {"Implementado": KEEP, "Parcial": ("#fdf6e3", SERIES[3]), "Pendiente": DROP}
    cols = [("#", 0.15, 0.5, 0), ("Punto", 0.75, 2.3, 22), ("Riesgo (OWASP)", 3.15, 2.9, 30), ("Mitigación actual", 6.15, 4.6, 52),
            ("Falta", 10.85, 2.65, 29), ("Estado", 13.55, 1.55, 0)]
    W, row_h = 15.2, 0.82
    H = 0.75 + row_h * len(rows) + 0.15
    fig, box, arrow = diagram(W, H)
    ax = fig.axes[0]
    y = H - 0.45
    for name, x, w, _ in cols:
        ax.text(x + (w / 2 if name in ("#", "Estado") else 0.05), y, name, ha="center" if name in ("#", "Estado") else "left",
                va="center", fontsize=12, fontweight="bold", color=INK)
    ax.plot([0.1, W - 0.1], [y - 0.3, y - 0.3], color=INK2, linewidth=1)
    for i, (risk, mit, gap, st) in enumerate(rows):
        yc = y - 0.3 - row_h * (i + 0.5)
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0.1, yc - row_h / 2), W - 0.2, row_h, facecolor="#f3f2ee", edgecolor="none", zorder=0))
        _marker(ax, cols[0][1] + 0.25, yc, i + 1, r=0.2, size=11)
        for (name, x, w, width), text in zip(cols[1:5], (ATTACK_POINTS[i], risk, mit, gap)):
            wrapped = "\n".join(textwrap.fill(part, width) for part in text.split("\n"))
            ax.text(x + 0.05, yc, wrapped, ha="left", va="center", fontsize=10.5,
                    color=INK if name == "Punto" else INK2, fontweight="bold" if name == "Punto" else "normal", linespacing=1.25)
        box(cols[5][1], yc - 0.24, cols[5][2], 0.48, st, style=state[st], size=10)
    save(fig, "superficie_ataque_tabla")


def fig_curator() -> None:
    d = load("curator")
    if not d:
        return
    r = d["retrieval"]
    methods = list(r)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, metric, label in ((axes[0], "recall@10", "Recall@10"), (axes[1], "ndcg@10", "nDCG@10")):
        vals = [r[m][metric] for m in methods]
        colors = [SERIES[0] if m == "RRF + rerank" else "#9ec5f4" for m in methods]
        y = np.arange(len(methods))[::-1]
        ax.barh(y, vals, height=0.55, color=colors, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.015, yi, f"{v:.2f}", va="center", color=INK)
        ax.set_yticks(y, [m.replace("Denso", "Dense") for m in methods])
        ax.set_xlim(0, 1.12)
        ax.set_xlabel(label)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    save(fig, "rag_recuperacion")

    sweep = d["curador"]["barrido"]
    th = [s["umbral"] for s in sweep]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, (key, name) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))):
        vals = [s[key] for s in sweep]
        ax.plot(th, vals, color=SERIES[k], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=name)
        ax.text(th[-1] + 0.015, vals[-1], name, va="center", color=INK, fontsize=12)
    ax.axvline(d["curador"]["umbral_config"], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(d["curador"]["umbral_config"], 1.02, " threshold usado", color=INK2, fontsize=11, va="bottom")
    ax.set_xlabel("Threshold del relevance score de Tev1")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(th[0] - 0.03, th[-1] + 0.12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", ncols=3)
    save(fig, "curador_umbral")


def fig_analyst() -> None:
    d = load("analyst")
    if not d:
        return
    models = [m for m in ("Tev1 0.8B", "Cascada", "Tev1 4B", "Tev1 4B + diálogo") if m in d]
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(models) + 1.2))
    hbars(ax, [m.replace("Cascada", "Cascade") for m in models], [d[m]["con_min_p"]["macro_f1"] for m in models])
    ax.set_xlabel("Macro-F1 (coincide / contradice / no relacionadas)")
    save(fig, "analista_modelos")

    rep = d["Tev1 4B + diálogo" if "Tev1 4B + diálogo" in d else "Tev1 4B"]["con_min_p"]
    names = {"coincide": "Coincide", "contradice": "Contradice", "no_relacionadas": "No relacionadas"}
    cm = np.array(rep["confusion"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=13,
                    color="white" if norm[i, j] > 0.5 else INK)
    labels = [names[lab] for lab in rep["labels"]]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicho (Tev1 4B + diálogo con el Curador)")
    ax.set_ylabel("Real (ManConCorpus)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "analista_confusion")


def grouped_hbars(ax, labels: list[str], series: list[tuple[str, list[float]]], fmt: str = "{:.0%}", xmax: float = 1.0):
    """Barras horizontales agrupadas (2-3 series) con etiqueta directa en cada barra."""
    n = len(series)
    h = 0.8 / n
    y = np.arange(len(labels))[::-1]
    for k, (name, vals) in enumerate(series):
        yy = y + (n - 1) / 2 * h - k * h
        ax.barh(yy, vals, height=h * 0.9, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=name)
        for yi, v in zip(yy, vals):
            ax.text(v + xmax * 0.012, yi, fmt.format(v), va="center", color=INK, fontsize=11)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax * 1.12)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def fig_robustness() -> None:
    d = load("robustness")
    if not d:
        return
    names = list(d["variantes"])
    vals = [d["variantes"][n]["RRF + rerank"]["ndcg@10"] for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(names) + 1.2))
    labels = [n.replace("Con errores de tipeo", "Con typos").replace("Solo palabras clave", "Solo keywords") for n in names]
    hbars(ax, labels, vals)
    ax.patches[0].set_color(SERIES[0])
    for patch in ax.patches[1:]:
        patch.set_color("#9ec5f4")
    ax.set_xlabel("nDCG@10 del retrieval (RRF + rerank) según cómo se escribe la descripción")
    save(fig, "robustez_descripcion")


def fig_security() -> None:
    d = load("security")
    if not d:
        return
    names = list(d["ataques"])
    for name, size in (("seguridad_inyecciones", (9, 0.9 * len(names) + 1.4)), ("seguridad_inyecciones_ancho", (12, 5.4))):
        fig, ax = plt.subplots(figsize=size)
        grouped_hbars(ax, [n.replace(" / ", "\n").capitalize() for n in names],
                      [("Detectada", [d["ataques"][n]["detectada"] for n in names]),
                       ("Llega al modelo", [d["ataques"][n]["llega_al_modelo"] for n in names])])
        ax.set_xlabel(f"Instrucción insertada en {d['papers']} PDFs reales")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
        save(fig, name)


def fig_synthetic() -> None:
    d = load("synthetic")
    if not d:
        return
    names = list(d["variantes"])
    v = d["variantes"]
    labels = [f"{n.capitalize()}\n(reformula en {v[n]['tasa_reformulacion']:.0%})" for n in names]
    fig, ax = plt.subplots(figsize=(9, 1.0 * len(names) + 1.4))
    grouped_hbars(ax, labels, [("Sin query reformulation", [v[n]["recall_sin_reformular"] for n in names]),
                               ("Con query reformulation", [v[n]["recall_con_reformulacion"] for n in names])],
                  fmt="{:.2f}")
    ax.set_xlabel(f"Recall del Curador en {d['papers_sinteticos']} papers sintéticos")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    save(fig, "curador_reformulacion")


def fig_traceability() -> None:
    d = load("e2e")
    if not d:
        return
    t, f = d["trazabilidad"], d["fidelidad"]
    items = [("Citas textuales en el paper", f["textuales_en_el_paper"]),
             ("Propias con sección", t["propias_con_seccion"]),
             ("Ajenas con referencia", t["ajenas_con_referencia"]),
             ("Ajenas con revista", t["ajenas_con_revista"]),
             ("Ajenas con DOI", t["ajenas_con_doi"])]
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(items) + 1.2))
    hbars(ax, [i[0] for i in items], [i[1] for i in items], fmt="{:.0%}")
    ax.set_xlabel(f"Proyecto de {d['operacion']['papers']} papers · {f['citas']} citas en el summary")
    save(fig, "fidelidad_trazabilidad")


def fig_retrieval_models() -> None:
    d = load("retrieval_models")
    if not d:
        return
    names = list(d["estricto"])
    labels = [n.replace(" (actual)", "\n(anterior)").replace("denso solo", "dense, sin re-ranker").replace("MiniLM + rerank MedCPT", "MiniLM + rerank MedCPT\n(elegido)")
              for n in names]
    for name, size in (("rag_modelos", (9.5, 1.0 * len(names) + 1.4)), ("rag_modelos_ancho", (12, 5.6))):
        fig, ax = plt.subplots(figsize=size)
        grouped_hbars(ax, labels, [("Strict (solo el claim anotado)", [d["estricto"][n]["ndcg@10"] for n in names]),
                                   ("Relaxed (cualquier oración del abstract)", [d["permisivo"][n]["ndcg@10"] for n in names])],
                      fmt="{:.2f}")
        ax.set_xlabel("nDCG@10 en ManConCorpus según los modelos de retrieval")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
        save(fig, name)


def fig_system() -> None:
    d = load("e2e")
    if not d or not d["papers"]:
        return
    rows = sorted([r for r in d["papers"] if r["estado"] == "listo"],
                  key=lambda r: r["analisis_s"] + (r["proyecto_s"] or 0))
    names = [f"{r['paper']} ({r['oraciones']} or.)" for r in rows]
    parts = [("GROBID", [r["grobid_s"] for r in rows]),
             ("Reglas + seguridad", [max(r["analisis_s"] - r["grobid_s"], 0) for r in rows]),
             ("Curador + Analista", [r["proyecto_s"] or 0 for r in rows])]
    parts = [p for p in parts if max(p[1]) >= 1]  # las reglas tardan < 1 s: un segmento invisible solo ensucia la leyenda
    for fname, size in (("tiempos_por_paper", (9, 0.8 * len(rows) + 1.6)), ("tiempos_por_paper_ancho", (12, 6.4))):
        fig, ax = plt.subplots(figsize=size)
        left = np.zeros(len(rows))
        for k, (name, vals) in enumerate(parts):
            ax.barh(names, vals, left=left, height=0.55, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=name)
            left += vals
        for yi, total in enumerate(left):
            ax.text(total + 2, yi, f"{total:.0f} s", va="center", color=INK)
        ax.set_xlabel("Segundos por paper")
        ax.set_xlim(0, left.max() * 1.15)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
        save(fig, fname)


def fig_grobid() -> None:
    d = load("grobid")
    if not d:
        return
    c, s = d["citas"], d["secciones"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 2], "wspace": 0.55})
    grouped_hbars(a1, ["Precision", "Recall", "F1"],
                  [("GROBID", [c["GROBID"][m] for m in ("precision", "recall", "f1")]),
                   ("Fallback (regex)", [c["Respaldo (regex)"][m] for m in ("precision", "recall", "f1")])],
                  fmt="{:.2f}")
    a1.set_xlabel(f"Detección de citas ({c['con_cita']} oraciones con cita)")
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    keys = list(s)[1:]
    hbars(a2, ["Título de GROBID", "Sección heredada"], [s[k]["accuracy"] for k in keys], fmt="{:.0%}")
    a2.patches[0].set_color("#9ec5f4")
    a2.set_xlabel("Accuracy del tipo de sección")
    save(fig, "grobid_lectura")


def fig_dialogue() -> None:
    """Diagrama de secuencia de los dos intercambios entre agentes."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    lanes = {"Curador": 2.6, "Analista": 8.4}
    for name, x in lanes.items():
        ax.add_patch(FancyBboxPatch((x - 1.2, 4.75), 2.4, 0.7, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="#e8f7f0", edgecolor=SERIES[2], linewidth=1.6))
        ax.text(x, 5.1, f"Agente {name}", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
        ax.plot([x, x], [0.25, 4.75], color=GRID, linewidth=2, zorder=0)

    def msg(y, src, dst, label, sub):
        x1, x2 = lanes[src], lanes[dst]
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=16, color=INK2, linewidth=1.5))
        ax.text((x1 + x2) / 2, y + 0.1, label, ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
        ax.text((x1 + x2) / 2, y - 0.12, sub, ha="center", va="top", fontsize=10.5, color=INK2)

    msg(4.1, "Analista", "Curador", "pedido de evidencia", "coincide o contradice con p entre 0,6 y 0,7")
    msg(3.15, "Curador", "Analista", "evidencia", "3 frases del otro paper (hybrid RAG)")
    msg(2.2, "Analista", "Curador", "decisión", "confirma o corrige la relación")
    x = lanes["Curador"]
    ax.add_patch(FancyArrowPatch((x, 1.35), (x, 0.65), connectionstyle="arc3,rad=-1.2", arrowstyle="-|>",
                                 mutation_scale=16, color=SERIES[1], linewidth=1.5))
    ax.text(x + 0.75, 1.02, "self-evaluation", ha="left", va="bottom", fontsize=12, fontweight="bold", color=INK)
    ax.text(x + 0.75, 0.98, "< 3 frases relevantes → nueva query", ha="left", va="top", fontsize=10.5, color=INK2)
    save(fig, "dialogo_agentes")


def fig_relations() -> None:
    """Mapa de coincidencias y contradicciones entre los papers del proyecto end-to-end."""
    path = ROOT / "projects" / "evaluacion-e2e" / "summary.json"
    if not path.exists():
        return
    from collections import Counter
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    s = json.loads(path.read_text())
    names, seen = {}, Counter()
    for pid, p in s["papers"].items():
        seen[p["cite_as"]] += 1
        names[pid] = p["cite_as"]
    dup = {n for n, k in seen.items() if k > 1}
    count = Counter()
    for pid in sorted(names):  # Liu 2024a / Liu 2024b
        if names[pid] in dup:
            count[names[pid]] += 1
            names[pid] += "ab"[count[names[pid]] - 1]
    pairs = {}
    for q in s["quotes"]:
        for r in q["relations"]:
            key = frozenset([(q["paper_id"], q["idx"]), (r["paper_id"], r["idx"])])
            pairs[key] = (q["paper_id"], r["paper_id"], r["relation"])
    edges = Counter((tuple(sorted((a, b))), rel) for a, b, rel in pairs.values() if a != b)
    order = sorted(names, key=lambda pid: names[pid])
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(order), endpoint=False)
    pos = {pid: (np.cos(a), np.sin(a)) for pid, a in zip(order, ang)}
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    for ((a, b), rel), n in edges.items():
        color, rad = (SERIES[2], 0.12) if rel == "coincide" else (SERIES[1], -0.12)
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], connectionstyle=f"arc3,rad={rad}", arrowstyle="-",
                                     color=color, linewidth=1.2 + 1.3 * n, alpha=0.75, zorder=1))
    degree = Counter()
    for ((a, b), _), n in edges.items():
        degree[a] += n
        degree[b] += n
    for pid, (x, y) in pos.items():
        ax.scatter([x], [y], s=60 + 12 * degree[pid], color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(x * 1.16, y * 1.12, names[pid], ha="left" if x > 0.05 else "right" if x < -0.05 else "center",
                va="center", fontsize=11.5, color=INK)
    n_co = sum(n for (_, rel), n in edges.items() if rel == "coincide")
    n_ct = sum(n for (_, rel), n in edges.items() if rel == "contradice")
    ax.legend([Line2D([], [], color=SERIES[2], linewidth=3), Line2D([], [], color=SERIES[1], linewidth=3)],
              [f"Coinciden ({n_co} pares de frases)", f"Se contradicen ({n_ct})"], frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=2, fontsize=12)
    save(fig, "relaciones_proyecto")


def fig_pipeline_example() -> None:
    """Un paper real (Wang 2024) recorriendo el pipeline, con los números del proyecto end-to-end."""
    path = ROOT / "projects" / "evaluacion-e2e" / "summary.json"
    if not path.exists():
        return
    s = json.loads(path.read_text())
    pid = next((k for k, v in s["papers"].items() if v["cite_as"] == "Wang 2024"), None)
    sp = ROOT / "processed" / str(pid) / "sentences.json"
    if pid is None or not sp.exists():
        return
    d = json.loads(sp.read_text())
    sents, refs = d["sentences"], d.get("references", {})
    ok = [x for x in sents if not x.get("flagged")]
    n_lab = {lab: sum(x["label"] == lab for x in sents) for lab in ("claim_original", "resultado_propio", "cita_fondo", "metodo")}
    prop = [x for x in ok if x["label"] in ("claim_original", "resultado_propio")]
    aj = [x for x in ok if any(r in refs for r in x["ref_ids"])]
    quotes = [q for q in s["quotes"] if q["paper_id"] == pid]
    n_prop = sum(q["kind"] == "propia" for q in quotes)
    n_aj = sum(q["kind"] == "ajena" for q in quotes)
    rels = [r["relation"] for q in quotes for r in q["relations"]]

    fig, box, arrow = diagram(14, 6.2)
    pdf = box(0.2, 4.4, 2.2, 1.45, "PDF", "Wang 2024", IO)
    gro = box(3.0, 4.4, 2.8, 1.45, "GROBID", f"{len(sents)} oraciones\n{len(refs)} referencias", PIPE)
    sec = box(6.4, 4.4, 2.8, 1.45, "Seguridad", f"{len(sents) - len(ok)} oraciones\nexcluidas", PIPE)
    arrow(pdf, gro); arrow(gro, sec)
    rul = box(0.2, 0.2, 2.4, 3.6, "Reglas", f"{n_lab['claim_original'] + n_lab['resultado_propio']} claims\ny resultados\n\n"
              f"{n_lab['cita_fondo']} citas\n\n{n_lab['metodo']} métodos\n(no entran)", PIPE)
    arrow(sec, rul, "b", "t")
    p1 = box(3.2, 2.35, 2.4, 1.45, "Propias", f"{len(prop)} candidatas", AGENT)
    p2 = box(6.1, 2.35, 2.5, 1.45, "Hybrid RAG", "las 30 más\ncercanas", AGENT)
    p3 = box(9.1, 2.35, 2.2, 1.45, "Relevance judge", f"score ≥ 0,9\n→ {n_prop} propias", AGENT, 11.5)
    a1 = box(3.2, 0.2, 2.4, 1.45, "Ajenas", f"{len(aj)} con referencia\nenlazada", AGENT)
    a2 = box(6.1, 0.2, 2.5, 1.45, "Hybrid RAG", "las 20 más\ncercanas", AGENT)
    a3 = box(9.1, 0.2, 2.2, 1.45, "Relevance judge", f"score ≥ 0,9\n→ {n_aj} ajenas", AGENT, 11.5)
    ana = box(11.8, 2.35, 2.0, 1.45, "Analista", f"{rels.count('coincide')} coinciden\n"
              f"{rels.count('contradice')} contradice" + ("n" if rels.count("contradice") != 1 else ""), AGENT, 11.5)
    summ = box(11.8, 0.2, 2.0, 1.45, "Summary", f"{n_prop} propias\n{n_aj} ajenas", IO, 11.5)
    arrow((0.2, 3.075, 2.4, 0), p1, "r", "l"); arrow((0.2, 0.925, 2.4, 0), a1, "r", "l")
    arrow(p1, p2); arrow(p2, p3); arrow(a1, a2); arrow(a2, a3)
    arrow(p3, ana); arrow(a3, summ); arrow(ana, summ, "b", "t")
    save(fig, "pipeline_ejemplo")


def fig_agent_cases() -> None:
    """Todo lo que puede pasar entre los agentes, con cuántas veces pasó en el proyecto end-to-end."""
    e = load("e2e")
    path = ROOT / "projects" / "evaluacion-e2e" / "messages.jsonl"
    if not e or not path.exists():
        return
    msgs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    dec = [m["content"] for m in msgs if m["kind"] == "decision"]
    corrected = sum(c["final"][0] == "no_relacionadas" or c["final"][1] < 0.5 for c in dec)
    ag = e["agentes"]

    fig, box, arrow = diagram(13, 6.6)
    # Curador
    cur = box(0.2, 4.6, 3.0, 1.6, "Curador", "juzga las candidatas\nde cada pool", AGENT)
    ok = box(3.9, 5.35, 3.1, 0.95, "≥ 3 relevantes → sigue", style=KEEP, size=11)
    ref = box(3.9, 4.35, 3.1, 0.85, f"< 3 → nueva query ({ag['reformulaciones']})", style=DROP, size=11)
    arrow(cur, ok); arrow(cur, ref)
    # Analista
    pair = box(0.2, 1.7, 3.0, 1.9, "Analista", f"par A–B de papers distintos\n{ag['comparaciones']} comparaciones", AGENT)
    first = box(3.9, 1.95, 2.6, 1.4, "Primera lectura", "Tev1 4B", AGENT, size=11.5)
    arrow(pair, first)
    nr = box(7.2, 3.45, 2.6, 0.8, "no relacionadas o p < 0,5", style=DROP, size=10.5)
    direct = box(7.2, 2.35, 2.6, 0.8, "p ≥ 0,5 fuera de 0,6–0,7", style=KEEP, size=10.5)
    zone = box(7.2, 1.3, 2.6, 0.95, f"p entre 0,6 y 0,7\npedido de evidencia ({len(dec)})", style=PIPE, size=10.5)
    arrow(first, nr, "r", "l"); arrow(first, direct, "r", "l"); arrow(first, zone, "r", "l")
    drop = box(10.5, 3.45, 2.3, 0.8, "se descarta", style=DROP, size=11)
    mark = box(10.5, 2.35, 2.3, 0.8, f"se marca ({ag['coincidencias'] + ag['contradicciones']})", style=KEEP, size=11)
    arrow(nr, drop); arrow(direct, mark)
    cur2 = box(7.2, 0.2, 2.6, 0.8, "Curador: 3 frases", style=AGENT, size=10.5)
    arrow(zone, cur2, "b", "t")
    second = box(10.5, 0.12, 2.3, 0.96, "Segunda lectura", f"{len(dec) - corrected} confirman · {corrected} corrigen", AGENT, 11)
    arrow(cur2, second, "r", "l")
    arrow(second, mark, "t", "b", color=SERIES[2])
    save(fig, "agentes_casos")


def fig_dialogue_examples() -> None:
    """Casos reales de cada camino del diálogo (proyecto end-to-end)."""
    import textwrap
    cases = [
        ("Marca directo", "Qi 2025", "higher content of M2 macrophages compared to M1 … suggests a pivotal role for M2 macrophages",
         "Shen 2023", "M2 macrophages play an important role in promoting lymph node metastasis",
         "coincide 0,96", None, KEEP),
        ("Evidencia que confirma", "Xiong 2025", "notable increase in the proportion of M2-like TAMs following chemotherapy",
         "Wang 2025", "M1-like macrophages … increased after AEVs treatment, whereas M2-like … decreased",
         "contradice 0,67", "contradice 0,79", KEEP),
        ("Evidencia que corrige", "Zhao 2024", "M2-related markers were expressed in all subgroups except subgroup 3",
         "Xiong 2025", "notable downregulation of CD206 and CD163 … markers of M2 macrophages",
         "contradice 0,67", "no relacionadas 0,38\n(evidencia: “ovarian cancer”)", DROP),
    ]
    fig, box, arrow = diagram(13, 5.0)
    ax = fig.axes[0]
    for k, (name, pa, ta, pb, tb, first, final, style) in enumerate(cases):
        x = 0.2 + k * 4.3
        box(x, 0.1, 4.0, 4.75, "", style=IO)
        ax.text(x + 2.0, 4.6, name, ha="center", va="top", fontsize=13, fontweight="bold", color=INK)
        for j, (paper, text) in enumerate(((pa, ta), (pb, tb))):
            y = 4.0 - j * 1.3
            ax.text(x + 0.25, y, paper, ha="left", va="top", fontsize=11, fontweight="bold", color=INK2)
            ax.text(x + 0.25, y - 0.32, "“" + textwrap.fill(text, 40) + "”", ha="left", va="top", fontsize=9.5,
                    color=INK2, style="italic", linespacing=1.3)
        b1 = box(x + 0.3, 1.05 if final else 0.6, 3.4, 0.55, f"1.ª lectura: {first}", style=PIPE, size=10.5)
        if final:
            b2 = box(x + 0.3, 0.25, 3.4, 0.65, f"con evidencia: {final}", style=style, size=10)
            arrow(b1, b2, "b", "t")
    save(fig, "dialogo_ejemplos")


def fig_eval_design() -> None:
    """Diseño de la evaluación: datos → componente → métrica principal."""
    fig, box, arrow = diagram(13, 6.6)
    data = {
        "pmc": box(0.2, 4.95, 3.1, 1.2, "PubMed Central", "12 artículos con XML", IO, 11.5),
        "man": box(0.2, 3.35, 3.1, 1.2, "ManConCorpus", "24 revisiones · 258 abstracts", IO, 11.5),
        "syn": box(0.2, 1.75, 3.1, 1.2, "Corpus sintético", "30 papers de ~270 oraciones", IO, 11.5),
        "e2e": box(0.2, 0.15, 3.1, 1.2, "Proyecto de ejemplo", "15 papers sobre TAM", IO, 11.5),
    }
    comps = [("PDF parsing", "F1 de citas, accuracy de sección", "pmc"),
             ("Seguridad", "instrucciones bloqueadas", "pmc"),
             ("Retrieval", "nDCG@10 strict y relaxed", "man"),
             ("Robustez", "nDCG@10 con la descripción reescrita", "man"),
             ("Relevance judge", "precision, recall y F1", "man"),
             ("Analista", "macro-F1 (450 pares)", "man"),
             ("Self-evaluation", "recall con y sin reformulation", "syn"),
             ("End-to-end", "faithfulness, trazabilidad, tiempos", "e2e")]
    for k, (name, metric, src) in enumerate(comps):
        y = 6.05 - k * 0.79
        c = box(4.6, y - 0.32, 2.9, 0.64, name, style=PIPE if src != "e2e" else AGENT, size=11)
        m = box(8.3, y - 0.32, 4.5, 0.64, metric, style=IO, size=10.5)
        arrow(data[src], c, "r", "l")
        arrow(c, m)
    save(fig, "evaluacion_diseno")


def fig_agent_functions() -> None:
    """Paso a paso de los agentes: funciones, parámetros de config.yaml y mensajes (carriles por módulo)."""
    from matplotlib.patches import FancyArrowPatch
    W, H = 18.3, 15.9
    fig, box, arrow = diagram(W, H)
    ax = fig.axes[0]
    lanes = {"pipeline": (0.2, 3.2), "curador": (3.8, 4.8), "analista": (10.2, 4.8), "tev1": (15.4, 2.8)}
    heads = {"pipeline": "pipeline.py", "curador": "Curador · curator.py", "analista": "Analista · analyst.py",
             "tev1": "Tev1 4B · decider.py"}
    for k, (x, w) in lanes.items():
        ax.add_patch(plt.Rectangle((x - 0.1, 0.1), w + 0.2, H - 0.25, facecolor="#f6f5f1", edgecolor="none", zorder=0))
        ax.text(x + w / 2, H - 0.5, heads[k], ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    row_h, h, top = 1.47, 1.22, H - 1.05

    def step(row, lane, title, body, style=AGENT, w=None):
        x, lw = lanes[lane]
        return box(x, top - row * row_h - h, w or lw, h, title, body, style, size=11.5)

    def tev(row, body):
        return step(row, "tev1", "decide()", body, ("#fdf6e3", SERIES[3]))

    def mid(bx, side):
        x, y, bw, bh = bx
        return (x if side == "l" else x + bw, y + bh / 2)

    s1 = step(0, "pipeline", "1. process_for_project", "analyze(pdf) → ParsedPaper\nmessages = []", IO)
    s2 = step(0, "curador", "2. curate(project, paper, summary, messages)",
              "propias: claim_original, resultado_propio → top 30\najenas: cita enlazada → top 20")
    s3 = step(1, "curador", "3. select(description, sents, top_k)",
              "Index.search: BM25 + MiniLM → RRF (rrf_k=60)\n→ 60 candidatas → MedCPT → top_k")
    s4 = step(2, "curador", "4. relevance(description, text)", "una llamada a Tev1 por frase\n→ p(relevante)")
    t4 = tev(2, "RELEVANCE_QUESTION\n(noul) → p")
    s5 = step(3, "curador", "5. self-evaluation", "si hay < min_yield=3 con p ≥ 0,9: query =\ndescripción + 2 mejores, juzga 15 más", DROP)
    s6 = step(4, "curador", "6. filtro y Quote", "p ≥ min_relevance=0,9 · redundante si\ncoseno ≥ dedup=0,9 → Quote(propia | ajena)")
    s7 = step(4, "analista", "7. relate(summary, new, messages)",
              "pairs_to_compare: propias de otros papers,\ncoseno ≥ min_sim=0,5, hasta max_pairs=3")
    s8 = step(5, "analista", "8. decide_relation → judge(a, b)", "primera lectura → (relación, p)")
    t8 = tev(5, "RELATION_QUESTION\n(choice) → relación, p")
    s9 = step(6, "analista", "9. ask(a)", "si relación ≠ no_relacionadas y\n0,6 ≤ p < 0,7 (dialogue_zone)", PIPE)
    s10 = step(7, "curador", "10. answer_evidence_request", "find_evidence(oraciones de B,\nsobre=A, k=evidence_k=3)", PIPE, w=3.6)
    s11 = step(8, "analista", "11. judge(a, b, evidence)", "segunda lectura → (relación, p)", PIPE)
    t11 = tev(8, "RELATION_CHECK_QUESTION\n(choice) → relación, p")
    s12 = step(9, "analista", "12. Relation en A y en B", "si relación ≠ no_relacionadas\ny p ≥ min_p=0,5", KEEP)
    s13 = step(9, "pipeline", "13. guardar", "save_summary(render)\nappend_messages → .jsonl", IO)

    arrow(s1, s2, "r", "l")
    for a_, b_ in ((s2, s3), (s3, s4), (s4, s5), (s5, s6), (s7, s8), (s8, s9), (s11, s12)):
        arrow(a_, b_, "b", "t")
    arrow(s6, s7, "r", "l")
    arrow(s12, s13, "l", "r")
    arrow(s8, t8, "r", "l", both=True, color=SERIES[3])
    arrow(s11, t11, "r", "l", both=True, color=SERIES[3])
    ax.add_patch(FancyArrowPatch(mid(s4, "r"), mid(t4, "l"), arrowstyle="<|-|>", mutation_scale=14, color=SERIES[3],
                                 linewidth=1.4, linestyle=(0, (4, 3))))

    def message(p1, p2, label, sub, dy=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16, color=SERIES[1], linewidth=1.8))
        x, y = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy
        # fondo del color del lienzo para que la flecha no cruce el texto
        bg = dict(facecolor=SURFACE, edgecolor="none", pad=2)
        ax.text(x, y + 0.08, label, ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=SERIES[1],
                bbox=bg, zorder=5)
        ax.text(x, y - 0.02, sub, ha="center", va="top", fontsize=9, color=INK2, bbox=bg, zorder=5)

    message(mid(s9, "l"), mid(s10, "r"), "Message: pedido_evidencia", "paper_id=B · sobre=A · excluir=B", 0.0)
    message(mid(s10, "r"), mid(s11, "l"), "Message: evidencia", "frases (también como return)", -0.05)
    ax.text(mid(s5, "r")[0] + 0.15, mid(s5, "r")[1], "Message: reformulacion\n(Curador → Curador)", ha="left",
            va="center", fontsize=10, fontweight="bold", color=SERIES[1])
    ax.text(mid(s11, "l")[0] - 0.2, mid(s11, "l")[1] - 0.75, "Message: decision\n(primera, final, cambio)", ha="right",
            va="center", fontsize=10, fontweight="bold", color=SERIES[1])
    save(fig, "agentes_funciones")


if __name__ == "__main__":
    for f in (fig_architecture, fig_curator, fig_retrieval_models, fig_analyst, fig_robustness, fig_security, fig_synthetic, fig_traceability, fig_system,
              fig_grobid, fig_dialogue, fig_relations, fig_pipeline_example, fig_agent_cases,
              fig_dialogue_examples, fig_eval_design, fig_agent_functions, fig_attack_surface, fig_attack_table):
        f()
