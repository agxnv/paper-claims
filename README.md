# paper-claims

Herramienta para armar el estado del arte de un proyecto, con API (FastAPI) e interfaz web (Streamlit). El usuario crea un **proyecto** (nombre + descripción),
le va agregando papers en PDF y, en segundo plano, se arma un **summary con citas textuales** de esos papers
relevantes al proyecto, agrupadas por paper y con su referencia (Autor Año, sección). En cada paper se separan las
oraciones que citan trabajo previo de los **claims originales** y **resultados propios**, que son los que entran al summary.

## Flujo

![Diagrama de flujo de paper-claims](reports/figures/arquitectura.png)

Todo corre en local: Tev1 (modelo de decisión de Together AI) en Ollama, embeddings y cross-encoder con
sentence-transformers. El summary es extractivo: solo oraciones textuales de los papers.

Salidas:
- `projects/<proyecto>/`: `project.json` (papers y su estado), `summary.json`, `summary.md`, `messages.jsonl`
  (diálogo entre agentes), `uploads/` (PDFs subidos).
- `processed/<nombre>_<hash>/` (cache por paper): `original.pdf`, `grobid.tei.xml`, `sentences.json`,
  `meta.json` (tiempos y llamadas a Tev1), `report.md`.

## Requisitos
| Componente | Versión | Para qué |
|---|---|---|
| Python + uv | 3.11 o 3.12 | el paquete `paper-claims` |
| Docker (o Colima en macOS) | cualquiera reciente | GROBID (servicio aparte, `docker-compose.yml`) |
| Ollama | 0.35 o superior | Tev1, modelo de decisión local |

## Instalación
```bash
make setup     # uv sync + ollama pull de los modelos + .env
make up        # levanta GROBID y espera a que responda
make check     # verifica GROBID, Ollama y modelos
```

## Uso
```bash
make api       # API en http://127.0.0.1:8000 
make gui       # en otra terminal: interfaz en http://localhost:8501
```

### API
Todo salvo `/health` y `/docs` requiere `Authorization: Bearer <PAPER_CLAIMS_TOKEN>` (definido en `.env`).

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/projects` | proyectos y estado de sus papers |
| `POST` | `/projects` | crea un proyecto: `{"name": ..., "description": ...}` |
| `POST` | `/projects/{p}/papers` | sube uno o más PDFs (multipart, campo `files`); vuelve enseguida y se procesan en segundo plano |
| `GET` | `/projects/{p}` | estado de cada paper (pendiente / procesando / listo / error) y tamaño del summary |
| `GET` | `/projects/{p}/summary` | summary en Markdown (lo que haya hasta el momento) |
| `GET` | `/projects/{p}/summary.json` | el mismo summary, estructurado |
| `GET` | `/projects/{p}/messages` | diálogo entre agentes: pedidos de evidencia, respuestas, decisiones revisadas y reformulaciones |
| `GET` | `/papers/{paper_id}/sentences` | oraciones de un paper con su etiqueta, la regla que la decidió y los trabajos que cita |

```bash
curl -H "Authorization: Bearer $TOKEN" -F files=@paper1.pdf -F files=@paper2.pdf \
     http://127.0.0.1:8000/projects/mi-proyecto/papers
```

## Evaluación
El informe técnico está en [`reports/informe_tecnico.pdf`](reports/informe_tecnico.pdf). 

| Parte | Datos |
|---|---|
| PDF parsing (GROBID) | 12 artículos de PubMed Central Open Access con su XML JATS |
| Retrieval, contexto y relevance judge | ManConCorpus (24 preguntas de revisiones sistemáticas, 2.738 oraciones) |
| Self-evaluation del Curador | 30 papers sintéticos armados con abstracts reales de ManConCorpus |
| Analista y diálogo | 450 pares de claims de ManConCorpus (tuning split y test split) |
| Robustez | las mismas preguntas reescritas: título, keywords, typos, en español |
| Seguridad | los 12 PDFs de PMC con instrucciones insertadas (ocultas y visibles) |
| Operación, faithfulness y trazabilidad | un proyecto de 15 papers de PMC sobre macrófagos asociados a tumores en cáncer de mama, procesado end-to-end |

Los datasets tienen licencias no comerciales: no se suben al repo, `eval/datasets.py` los baja.

**Recomendación de uso que sale de la evaluación:** escribir la descripción del proyecto **en inglés** (como los
papers). En español la calidad del retrieval cae a menos de un tercio.
