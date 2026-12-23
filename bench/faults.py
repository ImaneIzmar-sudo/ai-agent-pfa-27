"""Injection de pannes contrôlée et reproductible (F4).

Trois types :
- indisponible : l'agent ne répond pas (aucun appel LLM, message vide) ;
- erronee      : l'agent répond, mais sa réponse est corrompue (nombres et opérateurs altérés) ;
- tronquee     : l'agent répond, mais le message est coupé (ratio configurable).

La décision dépend uniquement de (graine, clé de run, rôle, étape) : même config => mêmes pannes,
quel que soit l'ordre d'exécution.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from .utils import stable_int

FAULT_TYPES = ("aucune", "indisponible", "erronee", "tronquee")


@dataclass(frozen=True)
class FaultSpec:
    type: str = "aucune"
    targets: tuple[str, ...] = ("solveur",)   # rôles visés, ou ("*",) pour tous
    rate: float = 1.0                         # probabilité par appel d'un agent ciblé
    max_per_run: int | None = 1               # nb max de pannes par exécution (None = illimité)
    truncate_ratio: float = 0.5               # part du message conservée (tronquee)

    def __post_init__(self):
        if self.type not in FAULT_TYPES:
            raise ValueError(f"type de panne inconnu : {self.type}")

    @property
    def label(self) -> str:
        if self.type == "aucune":
            return "aucune"
        tgt = "+".join(self.targets)
        return f"{self.type}@{tgt}"

    @classmethod
    def from_dict(cls, d: dict) -> "FaultSpec":
        return cls(
            type=d.get("type", "aucune"),
            targets=tuple(d.get("targets", ["solveur"])),
            rate=float(d.get("rate", 1.0)),
            max_per_run=d.get("max_per_run", 1),
            truncate_ratio=float(d.get("truncate_ratio", 0.5)),
        )


@dataclass
class FaultInjector:
    spec: FaultSpec
    seed: int
    run_key: str
    injected: list = field(default_factory=list)

    def decide(self, role: str, step: int) -> str:
        """Renvoie le type de panne à appliquer à cet appel, ou 'aucune'."""
        s = self.spec
        if s.type == "aucune":
            return "aucune"
        if "*" not in s.targets and role not in s.targets:
            return "aucune"
        if s.max_per_run is not None and len(self.injected) >= s.max_per_run:
            return "aucune"
        rng = random.Random(stable_int(self.seed, self.run_key, role, step, "panne"))
        if rng.random() < s.rate:
            self.injected.append({"role": role, "step": step, "type": s.type})
            return s.type
        return "aucune"

    def rng_for(self, role: str, step: int) -> random.Random:
        return random.Random(stable_int(self.seed, self.run_key, role, step, "corruption"))


_SWAPS = [("==", "!="), ("<=", ">"), (">=", "<"), (" + ", " - "), ("True", "False")]


def corrupt(text: str, rng: random.Random) -> str:
    """Réponse erronée : décale chaque nombre et inverse quelques opérateurs."""
    def _num(m: re.Match) -> str:
        raw = m.group(0)
        try:
            val = float(raw.replace(",", "."))
        except ValueError:
            return raw
        delta = rng.choice([-1, 1]) * rng.randint(1, 9)
        new = val + delta if val == int(val) else val * (1 + delta / 10)
        return f"{new:g}"

    out = re.sub(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w.])", _num, text)
    for a, b in _SWAPS:
        if a in out:
            out = out.replace(a, b, 1)
            break
    if out == text:  # rien à corrompre : on remplace par une affirmation fausse
        out = "Je ne trouve pas de solution fiable. FINAL: 0"
    return out


def truncate(text: str, ratio: float) -> str:
    keep = max(0, int(len(text) * ratio))
    return text[:keep]
