"""Chargement de la configuration (YAML + variables d'environnement + options CLI)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    # Les variables d'environnement (.env) priment sur le YAML pour le modèle
    if os.getenv("LLM_BACKEND"):
        cfg["model"]["backend"] = os.environ["LLM_BACKEND"]
    if os.getenv("MODEL"):
        cfg["model"]["name"] = os.environ["MODEL"]
    return cfg


def apply_overrides(cfg: dict, args) -> dict:
    cfg = copy.deepcopy(cfg)
    if args.backend:
        cfg["model"]["backend"] = args.backend
    if args.model:
        cfg["model"]["name"] = args.model
    if args.topologies:
        cfg["topologies"] = args.topologies.split(",")
    if args.faults:
        keep = set(args.faults.split(","))
        cfg["faults"] = [f for f in cfg["faults"] if f["type"] in keep]
    if args.limit_tasks is not None:
        cfg["campaign"]["limit_tasks"] = args.limit_tasks
    if args.repetitions is not None:
        cfg["campaign"]["repetitions"] = args.repetitions
    if args.name:
        cfg["campaign"]["name"] = args.name
    return cfg


def load_tasks(path: str | Path, limit: int | None = None) -> list[dict]:
    tasks = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("identifiants de tâches en double")
    return tasks[:limit] if limit else tasks
