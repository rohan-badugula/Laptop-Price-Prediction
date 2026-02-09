PYTHON ?= python

.PHONY: install train run test docker-build docker-run

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

train:
	$(PYTHON) scripts/train_model.py

run:
	streamlit run app.py

test:
	pytest -q

docker-build:
	docker build --target app -t laptop-price:app .

docker-run:
	docker run --rm -p 8501:8501 laptop-price:app
