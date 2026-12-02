.PHONY: setup up down check test api gui eval figures

MODELS := tev1:4b

setup:        ## dependencias de Python y modelos locales
	uv sync
	for m in $(MODELS); do ollama pull $$m; done
	test -f .env || cp .env.example .env

up:           ## levanta GROBID y espera a que responda
	docker compose up -d grobid
	curl -s --retry 40 --retry-delay 3 --retry-all-errors http://localhost:8070/api/isalive && echo

down:         ## apaga GROBID
	docker compose down

check:        ## verifica GROBID, Ollama y modelos
	uv run paper-claims-api --check

test:
	uv run pytest -q

api:          ## API FastAPI en http://127.0.0.1:8000 (docs en /docs); token en .env
	uv run --env-file .env paper-claims-api

gui:          ## interfaz Streamlit en http://localhost:8501 (necesita la API corriendo)
	uv run --env-file .env streamlit run src/paper_claims/gui.py

eval:         ## baja los datasets y corre toda la evaluación (requiere GROBID y Ollama con Tev1; ~2-3 h)
	ollama pull tev1:0.8b   # solo para comparar en la evaluación del Analista
	uv run --group eval python eval/run_eval.py all

figures:      ## figuras para el informe y la presentación en reports/figures/
	uv run --group eval python eval/figures.py
