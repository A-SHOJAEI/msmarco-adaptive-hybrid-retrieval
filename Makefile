PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
SHELL := /bin/bash
CONFIG ?= configs/full.yaml
VENV_PYTHON := .venv/bin/python

.PHONY: setup data train eval report all clean

setup:
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then \
		python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; \
		.venv/bin/python .venv/get-pip.py; \
	fi
	$(VENV_PYTHON) -m pip install --upgrade pip setuptools wheel
	$(VENV_PYTHON) -m pip install -r requirements.txt

data: setup
	$(VENV_PYTHON) scripts/run_data.py --config $(CONFIG)

train: setup data
	$(VENV_PYTHON) scripts/run_train.py --config $(CONFIG)

eval: setup train
	$(VENV_PYTHON) scripts/run_eval.py --config $(CONFIG)

report: setup
	$(VENV_PYTHON) scripts/run_report.py --config $(CONFIG)

all: setup data train eval report

clean:
	rm -rf artifacts/ data/ .cache/
