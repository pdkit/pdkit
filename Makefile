.PHONY: help clean package dev test

help:
	@echo "This project assumes that an active Python virtualenv is present."
	@echo "The following make targets are available:"
	@echo "  package    create package to upload to pypi"
	@echo "  dev	    install all relevant modules"
	@echo "  test	    test all relevant modules"

clean:
	rm -rf dist/*

dev:
	pip install --upgrade pip build twine pytest ruff
	pip install -e ".[all,dev]"
	pip freeze

test:
	pytest -v tests

package:
	python -m build --sdist