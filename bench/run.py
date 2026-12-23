"""Lance une campagne complète (F5, F6, F7, N5).

    python -m bench.run --config config/campagne.yaml --analyze
    python -m bench.run --backend mock --limit-tasks 3 --repetitions 1      # test rapide
    python -m bench.run --resume results/<dossier>                          # reprendre

Chaque exécution = 1 ligne JSON dans <dossier>/runs.jsonl (résultat, jetons, durée, messages).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

from .config import apply_overrides, load_config, load_tasks
from .faults import FaultSpec
from .grading import extract_final, grade
from .llm import make_llm
from .state import initial_state
from .topologies import Runtime, make_topology
from .utils import git_info, now_iso


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("langgraph", "langchain-core", "pandas", "numpy", "scipy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def execute(graph, task: dict, run_key: str, budget: int) -> dict:
    """Une exécution = une tâche, une topologie, une panne, une répétition."""
    t0 = time.perf_counter()
    error = None
    try:
        final = graph.invoke(initial_state(task, run_key),
                             config={"recursion_limit": 2 * budget + 10})
    except Exception as e:  # noqa: BLE001 — on journalise au lieu d'arrêter la campagne
        final, error = {"messages": [], "tokens_in": 0, "tokens_out": 0, "llm_calls": 0,
                        "faults": [], "steps": 0}, f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - t0
    msgs = final.get("messages", [])
    answer, source = extract_final(msgs)
    g = grade(task, answer) if error is None else {"success": False, "score": 0.0, "parsed": None}
    return {
        "success": g["success"], "score": round(g["score"], 4), "answer": answer[:2000],
        "answer_source": source, "grader_details": g["parsed"],
        "tokens_in": final.get("tokens_in", 0), "tokens_out": final.get("tokens_out", 0),
        "tokens_total": final.get("tokens_in", 0) + final.get("tokens_out", 0),
        "latency_s": round(latency, 3), "n_messages": len(msgs),
        "n_llm_calls": final.get("llm_calls", 0), "n_steps": final.get("steps", 0),
        "faults_injected": final.get("faults", []),
        "budget_exhausted": bool(final.get("budget_exhausted", False)),
        "llm_errors": sum(1 for m in msgs if m.get("error")),
        "error": error, "messages": msgs,
    }


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config/campagne.yaml")
    p.add_argument("--backend", choices=["ollama", "openai_compat", "mock"])
    p.add_argument("--model")
    p.add_argument("--topologies", help="liste séparée par des virgules")
    p.add_argument("--faults", help="types à garder, ex. aucune,indisponible")
    p.add_argument("--limit-tasks", type=int)
    p.add_argument("--repetitions", type=int)
    p.add_argument("--name")
    p.add_argument("--resume", help="dossier d'une campagne interrompue à compléter")
    p.add_argument("--analyze", action="store_true", help="lancer l'analyse à la fin")
    args = p.parse_args(argv)

    if args.resume:
        run_dir = Path(args.resume)
        cfg = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["config"]
    else:
        cfg = apply_overrides(load_config(args.config), args)
        git = git_info()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["campaign"]["results_dir"]) / f"{stamp}_{cfg['campaign']['name']}_{git['commit'][:7]}"
        run_dir.mkdir(parents=True, exist_ok=True)

    c = cfg["campaign"]
    tasks = load_tasks(c["tasks_file"], c.get("limit_tasks"))
    llm = make_llm(cfg)
    faults = [FaultSpec.from_dict(f) for f in cfg["faults"]]

    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        manifest = {"created": now_iso(), "git": git_info(), "versions": _versions(),
                    "llm": llm.describe(), "config": cfg, "n_tasks": len(tasks),
                    "command": " ".join(sys.argv)}
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    git = json.loads(manifest_path.read_text(encoding="utf-8"))["git"]

    runs_path = run_dir / "runs.jsonl"
    done = set()
    if runs_path.exists():
        done = {json.loads(l)["run_key"] for l in runs_path.read_text(encoding="utf-8").splitlines() if l}

    total = c["repetitions"] * len(cfg["topologies"]) * len(faults) * len(tasks)
    i = len(done)
    print(f"[banc] {total} exécutions prévues ({len(done)} déjà faites) -> {run_dir}", flush=True)

    with runs_path.open("a", encoding="utf-8") as out:
        for rep in range(c["repetitions"]):          # répétitions à l'extérieur : limite les biais
            for topo_name in cfg["topologies"]:     # temporels (charge machine, cache…)
                for fault in faults:
                    rt = Runtime(llm=llm, fault=fault, seed=c["seed"], budget=c["budget"])
                    graph = make_topology(topo_name, rt).build()
                    for task in tasks:
                        key = f"{topo_name}|{fault.label}|{task['id']}|r{rep}"
                        if key in done:
                            continue
                        res = execute(graph, task, key, c["budget"])
                        record = {
                            "run_key": key, "timestamp": now_iso(), "git_commit": git["commit"],
                            "git_dirty": git["dirty"], "backend": cfg["model"]["backend"],
                            "model": cfg["model"]["name"], "temperature": cfg["model"]["temperature"],
                            "seed": c["seed"], "topology": topo_name, "fault": fault.label,
                            "fault_type": fault.type, "repetition": rep, "task_id": task["id"],
                            "task_type": task["type"], **res,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out.flush()
                        i += 1
                        mark = "OK " if res["success"] else "KO "
                        print(f"[{i}/{total}] {mark} {key}  {res['tokens_total']} tok  "
                              f"{res['latency_s']:.1f}s", flush=True)

    if args.analyze:
        from .analyze import analyze
        analyze(run_dir)
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
