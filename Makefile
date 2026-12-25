PY := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: setup test smoke e2e freeze-check

setup:
	uv venv --python 3.12 .venv
	VIRTUAL_ENV=.venv uv pip install numpy scipy scikit-learn pandas pywavelets pyyaml pytest
	VIRTUAL_ENV=.venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu

test:        ## fast unit tests
	$(PYTEST) -m unit -q

smoke:       ## tiny synthetic end-to-end pass (<1 min)
	$(PYTEST) -m smoke -q

e2e:         ## larger synthetic slice: all front ends, screening, selection rule, robustness
	$(PYTEST) -m e2e -q

freeze-check: ## the frozen grid note must match its recorded hash
	$(PYTEST) tests/test_grid_frozen.py -q

# Real-data targets (ablate, robust on PTB-XL, S0 reproduction) are added once the data stage is approved.
