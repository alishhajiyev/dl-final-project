.PHONY: data test lint smoke compare reproduce api bench docker
data:        ## download the public data and build parquet files (CPU, about 1 min)
	python -m src.data.prepare
test:
	python -m pytest -q tests
lint:
	ruff check src tests
smoke:       ## must pass before any long run: the agent overfits five years of data
	python -m src.train --config configs/smoke_overfit.yaml
compare:     ## validation tables and figures for every trained agent -> runs/compare_val
	python -m src.eval.evaluate --part val
reproduce:   ## headline numbers on the TEST split from the released checkpoints -> runs/final
	python -m src.eval.reproduce
api:         ## demo on http://localhost:8000/ui  (API docs: /docs)
	uvicorn src.app.main:app --port 8000
bench:       ## CPU latency / size / memory -> runs/deploy_note.json
	python -m src.app.bench
docker:
	docker build -t sectorpilot . && docker run --rm -p 8000:8000 sectorpilot
