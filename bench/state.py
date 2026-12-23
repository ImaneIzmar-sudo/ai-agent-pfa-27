"""État partagé du graphe LangGraph (identique pour les 3 topologies)."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class BenchState(TypedDict, total=False):
    task: dict                                   # tâche (prompt public + métadonnées)
    run_key: str                                 # topologie|panne|tâche|répétition
    messages: Annotated[list, operator.add]      # journal de tous les messages
    steps: Annotated[int, operator.add]          # nb d'appels d'agents effectués
    next: str                                    # prochain nœud (routage)
    tokens_in: Annotated[int, operator.add]
    tokens_out: Annotated[int, operator.add]
    llm_calls: Annotated[int, operator.add]
    faults: Annotated[list, operator.add]        # pannes réellement injectées
    budget_exhausted: bool


def initial_state(task: dict, run_key: str) -> BenchState:
    return BenchState(task=task, run_key=run_key, messages=[], steps=0, next="",
                      tokens_in=0, tokens_out=0, llm_calls=0, faults=[], budget_exhausted=False)
