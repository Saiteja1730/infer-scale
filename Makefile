.PHONY: help install install-backend install-frontend dev backend frontend test lint build up down logs smoke migrate ml-data train-router measure-latency train-latency

help:
	@echo "install     install backend and frontend dependencies"
	@echo "dev         run gateway (:8000) and dashboard (:5173)"
	@echo "test        run the backend test suite"
	@echo "lint        ruff + oxlint"
	@echo "build       production frontend build"
	@echo "up / down   docker compose up / down"
	@echo "smoke       end-to-end smoke test against :8000"
	@echo "ml-data     build the query-complexity dataset"
	@echo "train-router train and compare the complexity classifiers"
	@echo "measure-latency  measure real latency on this machine (resumable)"
	@echo "train-latency    fit the latency predictor on those measurements"
	@echo "migrate     alembic upgrade head"

install: install-backend install-frontend

install-backend:
	cd backend && pip install -r requirements-dev.txt

install-frontend:
	cd frontend && npm ci

dev:
	./scripts/dev.sh

backend:
	cd backend && uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test:
	cd backend && python -m pytest

lint:
	cd backend && ruff check app tests
	cd frontend && npm run lint

build:
	cd frontend && npm run build

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f backend

smoke:
	./scripts/smoke.sh

migrate:
	cd backend && alembic upgrade head

ml-data:
	python ml/datasets/build_complexity_dataset.py

train-router:
	python ml/training/train_complexity_classifier.py

measure-latency:
	python ml/benchmarks/measure_latency.py --max-seconds 600

train-latency:
	python ml/training/train_latency_predictor.py

# --- Phase 5: laboratory ---------------------------------------------------
# Requires a llama.cpp build: set LAB_LLAMA_BIN to the directory holding
# llama-server and llama-perplexity.
lab:  ## run every laboratory experiment (quantization + optimizations)
	PYTHONPATH=. python3 -m lab.run --experiment all

lab-publish:  ## run the laboratory and store the results in a running gateway
	PYTHONPATH=. python3 -m lab.run --experiment all --publish --gateway $${GATEWAY:-http://127.0.0.1:8000}

docs-internals:  ## regenerate docs/inference-internals.md from the catalogue
	PYTHONPATH=. python3 lab/render_docs.py
