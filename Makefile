-include .env
export

PY ?= python

.PHONY: install lock test smoke mvp campagne analyse voir docker clean

install:            ## dépendances locales
	$(PY) -m pip install -r requirements.txt

lock:               ## fige les versions exactes installées (N1)
	$(PY) -m pip freeze > requirements.lock

test:               ## tests de plomberie, sans modèle
	$(PY) -m pytest -q tests

smoke:              ## bout en bout en 2 s avec le LLM factice
	$(PY) -m bench.run --backend mock --limit-tasks 3 --repetitions 1 --name smoke --analyze

mvp:                ## jalon 2 : 2 topologies, 10 tâches, sans panne
	$(PY) -m bench.run --limit-tasks 10 --topologies sequentiel,superviseur --faults aucune --name mvp --analyze

campagne:           ## campagne complète, pannes comprises (F7)
	./run_campaign.sh

analyse:            ## make analyse RUN=results/<dossier>
	$(PY) -m bench.analyze $(RUN)

voir:               ## visionneuse des exécutions : make voir RUN=results/<dossier>
	@echo "Ouvrez : http://localhost:8000/tools/visionneuse.html?runs=../$(RUN)/runs.jsonl&auto=1"
	$(PY) -m http.server 8000 --bind 127.0.0.1

docker:             ## tout dans Docker (Ollama + modèle + campagne)
	GIT_COMMIT=$$(git rev-parse HEAD 2>/dev/null) docker compose up --build --abort-on-container-exit bench

clean:
	rm -rf results/*/ .pytest_cache
