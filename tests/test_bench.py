"""Tests de plomberie (sans modèle) : python -m pytest -q"""
import json
from pathlib import Path

import pytest

from bench.config import load_tasks
from bench.faults import FaultInjector, FaultSpec, corrupt, truncate
from bench.grading import extract_final, grade, parse_number
from bench.llm import MockClient
from bench.run import execute
from bench.topologies import TOPOLOGIES, Runtime, make_topology

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_tasks(ROOT / "tasks" / "taches.jsonl")


# --- correction automatique ----------------------------------------------------------
@pytest.mark.parametrize("task", [t for t in TASKS if t["grader"] == "code"], ids=lambda t: t["id"])
def test_reference_solutions_pass_their_tests(task):
    """Les tests de chaque tâche de code sont cohérents avec la solution de référence."""
    assert grade(task, f"```python\n{task['reference_solution']}\n```")["success"]


@pytest.mark.parametrize("task", [t for t in TASKS if t["grader"] != "code"], ids=lambda t: t["id"])
def test_expected_answers_are_accepted(task):
    ans = json.dumps(task["expected"], ensure_ascii=False) if task["grader"] == "extraction" else str(task["expected"])
    assert grade(task, ans)["success"]


def test_numeric_parsing():
    assert parse_number("Le total est 1 440,50 MAD") == 1440.5
    assert parse_number("FINAL: -3.2") == -3.2
    assert parse_number("rien") is None


def test_extraction_partial_score():
    t = next(t for t in TASKS if t["id"] == "E02")
    r = grade(t, '{"ville": "marrakech", "date": "2027-02-06", "nombre_places": 70}')
    assert not r["success"] and r["score"] == pytest.approx(2 / 3)


def test_code_timeout_and_garbage():
    t = next(t for t in TASKS if t["id"] == "C03")
    assert not grade(t, "```python\nwhile True: pass\n```")["success"]
    assert not grade(t, "je ne sais pas")["success"]


def test_extract_final_fallback():
    msgs = [{"sender": "solveur", "content": "calcul\nRÉPONSE: 42"}]
    assert extract_final(msgs) == ("42", "repli_solveur")
    msgs.append({"sender": "verificateur", "content": "ok\nFINAL: 43"})
    assert extract_final(msgs) == ("43", "final")


# --- pannes --------------------------------------------------------------------------
def test_fault_injection_is_deterministic():
    spec = FaultSpec(type="erronee", targets=("*",), rate=0.5, max_per_run=None)
    a = [FaultInjector(spec, 42, "k").decide("solveur", s) for s in range(20)]
    b = [FaultInjector(spec, 42, "k").decide("solveur", s) for s in range(20)]
    assert a == b and "erronee" in a and "aucune" in a


def test_max_per_run_and_targets():
    inj = FaultInjector(FaultSpec(type="indisponible", targets=("solveur",)), 1, "k")
    assert inj.decide("analyste", 0) == "aucune"
    assert inj.decide("solveur", 1) == "indisponible"
    assert inj.decide("solveur", 2) == "aucune"


def test_corrupt_and_truncate():
    import random
    assert corrupt("RÉPONSE: 42", random.Random(0)) != "RÉPONSE: 42"
    assert truncate("abcdefgh", 0.5) == "abcd"


# --- topologies de bout en bout (LLM mock) -------------------------------------------
@pytest.mark.parametrize("topo", list(TOPOLOGIES))
@pytest.mark.parametrize("ftype", ["aucune", "indisponible", "erronee", "tronquee"])
def test_topologies_run_end_to_end(topo, ftype):
    rt = Runtime(llm=MockClient(p_correct=1.0), fault=FaultSpec(type=ftype), seed=42, budget=8)
    graph = make_topology(topo, rt).build()
    task = next(t for t in TASKS if t["id"] == "D01")
    res = execute(graph, task, f"{topo}|{ftype}|D01|r0", budget=8)
    assert res["error"] is None
    assert 1 <= res["n_messages"] <= 8
    if ftype == "aucune":
        assert res["success"] and res["answer_source"] == "final"
    else:
        assert res["faults_injected"], "la panne doit avoir été injectée"
    if ftype == "erronee":
        assert not res["success"], "un solveur corrompu doit faire échouer le mock"


def test_sequential_has_exactly_three_messages():
    rt = Runtime(llm=MockClient(1.0), fault=FaultSpec(), seed=1, budget=8)
    res = execute(make_topology("sequentiel", rt).build(), TASKS[0], "s|aucune|x|r0", 8)
    assert [m["sender"] for m in res["messages"]] == ["analyste", "solveur", "verificateur"]


def test_budget_stops_runaway_p2p():
    class Chatty(MockClient):  # n'écrit jamais FINAL
        def chat(self, messages, *, seed, ctx=None):
            r = super().chat(messages, seed=seed, ctx=ctx)
            r.content = "je réfléchis\nDEST: analyste" if ctx["role"] != "analyste" else "DEST: solveur"
            return r
    rt = Runtime(llm=Chatty(), fault=FaultSpec(), seed=1, budget=5)
    res = execute(make_topology("pair_a_pair", rt).build(), TASKS[0], "p|aucune|x|r0", 5)
    assert res["n_messages"] == 5 and res["budget_exhausted"]


def _scripted_p2p(replies: dict):
    """Pair à pair avec des réponses imposées par rôle (la dernière se répète)."""
    class Scripted(MockClient):
        def chat(self, messages, *, seed, ctx=None):
            r = super().chat(messages, seed=seed, ctx=ctx)
            r.content = replies[ctx["role"]]
            return r
    rt = Runtime(llm=Scripted(), fault=FaultSpec(), seed=1, budget=8)
    return execute(make_topology("pair_a_pair", rt).build(), TASKS[0], "p|aucune|x|r0", 8)


def test_p2p_analyst_cannot_conclude():
    """L'analyste qui recopie DEST et FINAL (ou FINAL seul) ne termine pas l'exécution."""
    for analyst in ("DEST: solveur\n\nFINAL: mon plan", "FINAL: mon plan"):
        res = _scripted_p2p({"analyste": analyst, "solveur": "RÉPONSE: 1\nDEST: verificateur",
                             "verificateur": "Vérifié.\nFINAL: 1"})
        assert [m["sender"] for m in res["messages"]] == ["analyste", "solveur", "verificateur"]
        assert res["answer"] == "1"


def test_p2p_dest_wins_over_final():
    """Un solveur qui écrit FINAL puis DEST passe la main au lieu de conclure."""
    res = _scripted_p2p({"analyste": "DEST: solveur", "solveur": "FINAL: 1\nDEST: verificateur",
                         "verificateur": "Vérifié.\nFINAL: 1"})
    assert [m["sender"] for m in res["messages"]] == ["analyste", "solveur", "verificateur"]
    res = _scripted_p2p({"analyste": "DEST: solveur", "solveur": "RÉPONSE: 1\nFINAL: 1",
                         "verificateur": "inutile"})
    assert [m["sender"] for m in res["messages"]] == ["analyste", "solveur"]
