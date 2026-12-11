PYTHON ?= python

.PHONY: install test lint benchmark-baseline serve dashboard clean

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

benchmark-baseline:
	$(PYTHON) -m llm_optimizer.benchmark --config configs/baseline.yaml

serve:
	$(PYTHON) -m uvicorn llm_optimizer.serving.app:app --host 0.0.0.0 --port 8000

dashboard:
	$(PYTHON) -m streamlit run src/llm_optimizer/dashboard/app.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
