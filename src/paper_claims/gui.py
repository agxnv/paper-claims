"""GUI (Streamlit). Solo habla con la API por HTTP; no importa nada del procesamiento.

    uv run streamlit run src/paper_claims/gui.py
"""
import os

import httpx
import streamlit as st

API = os.environ.get("PAPER_CLAIMS_API", "http://127.0.0.1:8000")
TOKEN = os.environ.get("PAPER_CLAIMS_TOKEN", "")
STATUS = {"pendiente": "⏳ pendiente", "procesando": "⚙️ procesando", "listo": "✅ listo", "error": "❌ error"}

st.set_page_config(page_title="paper-claims", page_icon="📄", layout="wide")


def api(method: str, path: str, **kw) -> httpx.Response | None:
    """Respuesta de la API, o None si devolvió error (el error ya se muestra en pantalla)."""
    try:
        r = httpx.request(method, f"{API}{path}", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=120, **kw)
    except httpx.HTTPError:
        st.error(f"No se pudo conectar con la API en {API}. ¿Está corriendo `make api`?")
        st.stop()
    if r.status_code >= 400:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"Error {r.status_code}: {detail}")
        return None
    return r


# ---------- barra lateral: proyectos ----------
with st.sidebar:
    st.header("Proyectos")
    project_list = (r.json() if (r := api("GET", "/projects")) else [])
    slugs = [p["slug"] for p in project_list]
    names = {p["slug"]: p["name"] for p in project_list}
    current = st.selectbox("Proyecto", slugs, format_func=names.get, index=None if not slugs else 0,
                           placeholder="Todavía no hay proyectos")

    with st.expander("Nuevo proyecto", expanded=not slugs):
        with st.form("new_project", clear_on_submit=True):
            name = st.text_input("Nombre")
            description = st.text_area("Descripción", help="Una o dos oraciones con el tema o la pregunta de "
                                       "investigación, en inglés como los papers. Contra esto se mide qué citas "
                                       "son relevantes.")
            if st.form_submit_button("Crear") and (r := api("POST", "/projects",
                                                           json={"name": name, "description": description})):
                st.success("Proyecto creado")
                st.rerun()

if not current:
    st.title("paper-claims")
    st.write("Creá un proyecto en la barra lateral y agregale papers en PDF. A medida que se procesan, se arma un "
             "summary con las frases relevantes de cada paper, separadas en propias (lo que aportan los autores) y "
             "ajenas (lo que atribuyen a otros trabajos, con la referencia), y marcando qué papers coinciden o se "
             "contradicen.")
    st.stop()

# ---------- proyecto ----------
if not (r := api("GET", f"/projects/{current}")):
    st.stop()
status = r.json()
st.title(status["name"])
st.caption(status["description"])

with st.form("upload", clear_on_submit=True):
    files = st.file_uploader("Agregar papers (PDF)", type="pdf", accept_multiple_files=True)
    if st.form_submit_button("Agregar al proyecto") and files:
        r = api("POST", f"/projects/{current}/papers",
                files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in files])
        if r:
            st.success(f"{len(r.json())} paper(s) en cola. El summary se actualiza solo a medida que se procesan.")


def reference(sentence: dict) -> str:
    """"Kumar 2014 · doi:10.1038/... ; Smith 2015 · sin DOI" para las citas; vacío para las propias."""
    if sentence["label"] != "cita_fondo":
        return ""
    if not sentence["cited"]:
        return "sin referencia identificada"
    return "; ".join(f"{' '.join(x for x in (c['first_author'], c['year']) if x) or c['title'][:40]} · "
                     f"{'doi:' + c['doi'] if c['doi'] else 'sin DOI'}" for c in sentence["cited"])


KIND = {"pedido_evidencia": "pide evidencia", "evidencia": "responde con evidencia",
        "decision": "decide", "reformulacion": "reformula su búsqueda"}


def dialog(project: str, names: dict[str, str]) -> None:
    """Mensajes entre el Curador y el Analista, del más reciente al más viejo."""
    if not (r := api("GET", f"/projects/{project}/messages")):
        return
    msgs = r.json()
    if not msgs:
        st.info("Todavía no hubo intercambios entre agentes.")
        return
    revised = sum(m["kind"] == "decision" and m["content"].get("cambio") for m in msgs)
    st.caption(f"{len(msgs)} mensajes · {sum(m['kind'] == 'pedido_evidencia' for m in msgs)} pedidos de evidencia · "
               f"{revised} decisiones revisadas · {sum(m['kind'] == 'reformulacion' for m in msgs)} reformulaciones")
    for m in reversed(msgs[-200:]):
        c, who = m["content"], f"**{m['sender'].capitalize()}** {KIND[m['kind']]}"
        paper = names.get(m["paper_id"], m["paper_id"])
        with st.chat_message("assistant" if m["sender"] == "curador" else "user",
                             avatar="📚" if m["sender"] == "curador" else "🔎"):
            if m["kind"] == "pedido_evidencia":
                st.markdown(f"{who} a {paper} ({c.get('motivo', '')}): _{c['sobre']}_")
            elif m["kind"] == "evidencia":
                st.markdown(f"{who} de {paper}:\n" + "\n".join(f"- {t}" for t in c["frases"]))
            elif m["kind"] == "decision":
                first, final = c["primera"], c["final"]
                verdict = "cambió" if c["cambio"] else "confirmó"
                st.markdown(f"{who}: {verdict} — primera lectura **{first[0]}** ({first[1]:.2f}), "
                            f"con evidencia **{final[0]}** ({final[1]:.2f})")
            else:
                st.markdown(f"{who} en {paper}: {c['motivo']}")


@st.fragment(run_every=5)
def live():
    """Se refresca cada 5 s: estado de los papers y summary."""
    if not (r := api("GET", f"/projects/{current}")):
        return
    s = r.json()
    papers = s["papers"]
    stats = s["summary"]
    cols = st.columns(5)
    cols[0].metric("Papers listos", f"{sum(p['status'] == 'listo' for p in papers)}/{len(papers)}")
    cols[1].metric("Citas propias", stats.get("propias", 0))
    cols[2].metric("Citas ajenas", stats.get("ajenas", 0))
    cols[3].metric("Coincidencias", stats.get("coincidencias", 0))
    cols[4].metric("Contradicciones", stats.get("contradicciones", 0))

    if papers:
        st.dataframe([{"Título": p["title"] or p["file"], "Primer autor": p["first_author"], "Año": p["year"],
                       "Estado": STATUS[p["status"]], "Error": p["error"]} for p in papers],
                     hide_index=True, use_container_width=True)

    tab_summary, tab_paper, tab_dialog = st.tabs(["Summary", "Oraciones por paper", "Diálogo entre agentes"])
    with tab_dialog:
        dialog(current, {p["paper_id"]: p["cite_as"] or p["file"] for p in papers})
    with tab_summary:
        md = r.text if (r := api("GET", f"/projects/{current}/summary")) else ""
        if md:
            st.download_button("Descargar summary.md", md, file_name=f"{current}-summary.md")
            st.markdown(md)
        else:
            st.info("Todavía no hay citas: agregá papers y esperá a que se procesen.")
    with tab_paper:
        ready = [p for p in papers if p["status"] == "listo"]
        if not ready:
            st.info("Ningún paper terminó de procesarse todavía.")
            return
        pick = st.selectbox("Paper", ready, format_func=lambda p: f"{p['cite_as']} — {p['title']}" if p["title"] else p["file"],
                            key="paper_pick")
        if not (r := api("GET", f"/papers/{pick['paper_id']}/sentences")):
            return
        sents = r.json()
        st.dataframe([{"Tipo": "Cita" if x["label"] == "cita_fondo" else "Claim propio",
                       "Referencia": reference(x), "Oración": x["text"], "Etiqueta": x["label"],
                       "Regla": x["rule"], "Sección": x["section"]} for x in sents],
                     hide_index=True, use_container_width=True,
                     column_config={"Oración": st.column_config.TextColumn(width="large"),
                                    "Referencia": st.column_config.TextColumn(width="medium")})


live()
