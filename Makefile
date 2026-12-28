.PHONY: install run test lint typecheck check evals evals-full up down

install:
	pip install -e ".[dev]"

run:
	uvicorn contract_intel.main:app --reload

test:
	pytest

lint:
	ruff check . && ruff format --check .

typecheck:
	mypy src

check: lint typecheck test

evals:
	python -m contract_intel.evals offline && python -m contract_intel.evals check

evals-full:
	python -m contract_intel.evals run

up:
	docker compose up --build -d

down:
	docker compose down
