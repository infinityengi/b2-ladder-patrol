PY ?= python3

.PHONY: test lint demo verify

test:
	@$(PY) -m pytest -q -m "not gpu" tests

lint:
	@$(PY) -m compileall -q lp_* tests
	@$(PY) -m ruff check .

verify:
	@$(PY) -m lp_core.sensor_spec --check
	@$(PY) -m scripts.verify_evidence

demo:
	@$(PY) scripts/room4_demo.py
