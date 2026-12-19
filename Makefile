# Thin wrapper: every target is implemented in tasks.py so that it also works on
# Windows without GNU make (`python tasks.py <target>`).

PYTHON ?= python

.PHONY: help install lint format test cov check experiments figures report clean

help:
	$(PYTHON) tasks.py help

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint format test cov check experiments figures report clean:
	$(PYTHON) tasks.py $@
