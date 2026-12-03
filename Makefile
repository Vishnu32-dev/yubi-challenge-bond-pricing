.PHONY: install run test bench serve docker-build docker-run

PYTHON ?= python

install:
	$(PYTHON) -m pip install --no-cache-dir -r requirements.txt

run:
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

bench:
	$(PYTHON) -m src.cli bench --count 100000

serve:
	$(PYTHON) -m src.cli serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-bond-engine .

docker-run:
	docker run --rm yubi-bond-engine
