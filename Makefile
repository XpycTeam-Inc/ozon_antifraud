.PHONY: help install build up down test lint check train train-all anomaly clean

help:
	@echo "Available commands:"
	@echo "  make install    - Install dependencies"
	@echo "  make build      - Build Docker image"
	@echo "  make up         - Start services"
	@echo "  make down       - Stop services"
	@echo "  make test       - Run tests"
	@echo "  make lint       - Run linter"
	@echo "  make check      - Run linter and tests"
	@echo "  make train      - Train LR model"
	@echo "  make train-all  - Train all models"
	@echo "  make anomaly    - Train anomaly detector"
	@echo "  make clean      - Remove artifacts"

install:
	pip install -e .

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

test:
	pytest tests/ -v

lint:
	ruff check src/ scripts/ tests/

check: lint test

train:
	python scripts/train.py --config configs/model_lr.yaml

train-all:
	python scripts/train.py --config configs/model_lr.yaml
	python scripts/train.py --config configs/model_rf.yaml
	python scripts/train.py --config configs/model_lgbm.yaml

anomaly:
	python scripts/train_anomaly.py

clean:
	rm -rf artifacts/models/*.joblib artifacts/metrics/*.json
	find . -type d -name __pycache__ -exec rm -rf {} +