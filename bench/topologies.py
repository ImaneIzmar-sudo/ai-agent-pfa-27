"""Les trois topologies (F1), construites avec LangGraph sur les mêmes nœuds d'agents.

Chaque topologie définit trois choses :
- la structure du graphe (qui peut passer la main à qui) ;
- la visibilité : quels messages un agent reçoit ;
- le routage après chaque message.

  sequentiel   : analyste -> solveur -> verificateur -> FIN. Chaque agent ne voit que le message
                 de son prédécesseur (vraie chaîne).
  superviseur  : superviseur <-> {analyste, solveur, verificateur}. Le superviseur choisit le
                 suivant ; il centralise et retransmet toute la conversation.
  pair_a_pair  : chaque agent choisit son destinataire ('DEST: x') ; seuls le solveur et le
                 verificateur peuvent conclure ('FINAL:'), et un DEST valide l'emporte sur FINAL.
                 Un agent ne voit que les messages qui lui sont adressés (et les siens).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from langgraph.graph import END, START, StateGraph

from .faults import FaultInjector, FaultSpec, corrupt, truncate
from .llm import LLMError, call_seed
from .prompts import WORKERS, system_prompt, user_prompt
from .state import BenchState

FINAL_RE = re.compile(r"FINAL\s*:", re.I)
DEST_RE = re.compile(r"DEST\s*:\s*\**\s*(analyste|solveur|v[ée]rificateur)", re.I)
NEXT_RE = re.compile(r"SUIVANT\s*:\s*\**\s*(analyste|solveur|v[ée]rificateur|fin)", re.I)


def _norm_role(r: str) -> str:
    r = r.lower().replace("é", "e")
    return "FIN" if r == "fin" else r


@dataclass
class Runtime:
    """Ce dont un nœud a besoin pour s'exécuter."""
    llm: object
    fault: FaultSpec
    seed: int
    budget: int
    injectors: dict = field(default_factory=dict)

    def injector(self, run_key: str) -> FaultInjector:
        if run_key not in self.injectors:
            self.injectors[run_key] = FaultInjector(self.fault, self.seed, run_key)
        return self.injectors[run_key]


class Topology:
    name: str = ""
    roles: tuple[str, ...] = WORKERS

    def __init__(self, rt: Runtime):
        self.rt = rt

    # --- à définir par chaque topologie -------------------------------------------
    def visible(self, messages: list[dict], role: str) -> list[dict]:
        raise NotImplementedError

    def route_after(self, role: str, content: str, state: BenchState) -> str:
        raise NotImplementedError

    def wire(self, g: StateGraph) -> None:
        raise NotImplementedError

    # --- commun ---------------------------------------------------------------------
    def node(self, role: str) -> Callable[[BenchState], dict]:
        def _run(state: BenchState) -> dict:
            return self._run_agent(role, state)
        _run.__name__ = f"agent_{role}"
        return _run

    def _run_agent(self, role: str, state: BenchState) -> dict:
        step = state["steps"]
        if step >= self.rt.budget:  # budget d'appels épuisé : on arrête proprement
            return {"next": END, "budget_exhausted": True}

        inj = self.rt.injector(state["run_key"])
        visible = self.visible(state["messages"], role)
        chat = [{"role": "system", "content": system_prompt(role, self.name)},
                {"role": "user", "content": user_prompt(state["task"], visible)}]
        fault = inj.decide(role, step)
        content, t_in, t_out, calls, error = "", 0, 0, 0, None
        t0 = time.perf_counter()

        if fault != "indisponible":
            try:
                visited = sorted({m["sender"] for m in state["messages"]})
                resp = self.rt.llm.chat(
                    chat, seed=call_seed(self.rt.seed, state["run_key"], step, role),
                    ctx={"role": role, "topology": self.name, "task": state["task"],
                         "step": step, "visited": visited},
                )
                content, t_in, t_out, calls = resp.content, resp.tokens_in, resp.tokens_out, 1
            except LLMError as e:  # vraie erreur : journalisée, n'arrête pas la campagne
                error = str(e)
            if fault == "erronee":
                content = corrupt(content, inj.rng_for(role, step))
            elif fault == "tronquee":
                content = truncate(content, self.rt.fault.truncate_ratio)

        nxt = self.route_after(role, content, state)
        msg = {"step": step, "sender": role, "receiver": None if nxt == END else nxt,
               "content": content, "fault": fault, "error": error,
               "tokens_in": t_in, "tokens_out": t_out,
               "latency_s": round(time.perf_counter() - t0, 4)}
        out = {"messages": [msg], "steps": 1, "next": nxt, "tokens_in": t_in,
               "tokens_out": t_out, "llm_calls": calls}
        if fault != "aucune":
            out["faults"] = [{"role": role, "step": step, "type": fault}]
        if nxt == END and step + 1 >= self.rt.budget and not FINAL_RE.search(content):
            out["budget_exhausted"] = True
        return out

    def _budget_left(self, state: BenchState) -> bool:
        return state["steps"] + 1 < self.rt.budget

    def build(self):
        g = StateGraph(BenchState)
        for r in self.roles:
            g.add_node(r, self.node(r))
        self.wire(g)
        return g.compile()


class Sequential(Topology):
    name = "sequentiel"
    ORDER = {"analyste": "solveur", "solveur": "verificateur", "verificateur": END}

    def visible(self, messages, role):
        return [m for m in messages if m.get("receiver") == role]

    def route_after(self, role, content, state):
        return self.ORDER[role]

    def wire(self, g):
        g.add_edge(START, "analyste")
        g.add_edge("analyste", "solveur")
        g.add_edge("solveur", "verificateur")
        g.add_edge("verificateur", END)


class Supervisor(Topology):
    name = "superviseur"
    roles = ("superviseur",) + WORKERS

    def visible(self, messages, role):
        return list(messages)  # le superviseur centralise et retransmet tout

    def route_after(self, role, content, state):
        if role != "superviseur":
            return "superviseur"
        if not self._budget_left(state):
            return END
        m = NEXT_RE.search(content or "")
        choice = _norm_role(m.group(1)) if m else None
        if choice == "FIN":
            return END
        if choice in WORKERS:
            return choice
        # Réponse illisible ou superviseur en panne : repli déterministe
        done = {msg["sender"] for msg in state["messages"]}
        for r in WORKERS:
            if r not in done:
                return r
        return END

    def wire(self, g):
        g.add_edge(START, "superviseur")
        g.add_conditional_edges("superviseur", lambda s: s["next"],
                                {**{r: r for r in WORKERS}, END: END})
        for r in WORKERS:
            g.add_edge(r, "superviseur")


class PeerToPeer(Topology):
    name = "pair_a_pair"
    FALLBACK = {"analyste": "solveur", "solveur": "verificateur", "verificateur": "solveur"}

    def visible(self, messages, role):
        return [m for m in messages if m.get("receiver") == role or m["sender"] == role]

    CAN_CONCLUDE = ("solveur", "verificateur")  # l'analyste ne donne jamais la réponse finale

    def route_after(self, role, content, state):
        if not self._budget_left(state):
            return END
        # Un DEST valide l'emporte sur FINAL : un petit modèle recopie souvent les deux formats
        # dans le même message ; l'agent demande alors explicitement à passer la main.
        m = DEST_RE.findall(content or "")
        dest = _norm_role(m[-1]) if m else None
        if dest in WORKERS and dest != role:
            return dest
        if role in self.CAN_CONCLUDE and FINAL_RE.search(content or ""):
            return END
        return self.FALLBACK[role]  # pas de destinataire valide (ex. message tronqué)

    def wire(self, g):
        g.add_edge(START, "analyste")
        targets = {**{r: r for r in WORKERS}, END: END}
        for r in WORKERS:
            g.add_conditional_edges(r, lambda s: s["next"], targets)


TOPOLOGIES = {t.name: t for t in (Sequential, Supervisor, PeerToPeer)}


def make_topology(name: str, rt: Runtime) -> Topology:
    if name not in TOPOLOGIES:
        raise ValueError(f"topologie inconnue : {name} (choix : {', '.join(TOPOLOGIES)})")
    return TOPOLOGIES[name](rt)
