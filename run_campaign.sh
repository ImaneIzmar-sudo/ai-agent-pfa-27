#!/usr/bin/env bash
# Campagne complète + analyse (F7). Options passées telles quelles à bench.run, ex. :
#   ./run_campaign.sh --limit-tasks 10 --topologies sequentiel,superviseur --faults aucune
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests          # on ne mesure pas avec une plomberie cassée
python -m bench.run --config "${CONFIG:-config/campagne.yaml}" --analyze "$@"
