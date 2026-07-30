.PHONY: install install-train test lint smoke collect validate doctor

install:
	python -m pip install -c requirements/constraints-ubuntu.txt -e ".[vision,dev]"

install-train:
	python -m pip install -c requirements/constraints-ubuntu.txt -e ".[vision,train,dev]"

test:
	python -m pytest

lint:
	python -m ruff check src tests

smoke:
	dexvla smoke --steps 12

doctor:
	./scripts/verify_ubuntu.sh

collect:
	dexvla collect --episodes 2 --max-steps 80 --output datasets/smoke_npz

validate:
	dexvla validate datasets/smoke_npz
