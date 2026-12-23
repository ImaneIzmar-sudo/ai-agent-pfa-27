"""Clients LLM : Ollama (local), API compatible OpenAI (offre gratuite), et mock (tests).

On appelle les API HTTP directement (urllib) pour récupérer les compteurs de jetons
exacts renvoyés par le serveur, sans dépendance supplémentaire.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .utils import stable_int


@dataclass
class LLMResponse:
    content: str
    tokens_in: int
    tokens_out: int
    latency_s: float


class LLMError(RuntimeError):
    """Erreur réelle (réseau, serveur) — distincte des pannes injectées."""


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _RetryMixin:
    retries: int = 2

    def _with_retry(self, fn):
        last = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last = e
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"{type(last).__name__}: {last}")


class OllamaClient(_RetryMixin):
    def __init__(self, model: str, host: str, temperature: float, num_ctx: int,
                 max_tokens: int, timeout_s: float):
        self.model, self.host = model, host.rstrip("/")
        self.temperature, self.num_ctx = temperature, num_ctx
        self.max_tokens, self.timeout_s = max_tokens, timeout_s

    def chat(self, messages: list[dict], *, seed: int, ctx: dict | None = None) -> LLMResponse:
        payload = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": self.temperature, "seed": seed,
                        "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }
        t0 = time.perf_counter()
        data = self._with_retry(lambda: _post_json(f"{self.host}/api/chat", payload, {}, self.timeout_s))
        return LLMResponse(
            content=data.get("message", {}).get("content", ""),
            tokens_in=int(data.get("prompt_eval_count", 0) or 0),
            tokens_out=int(data.get("eval_count", 0) or 0),
            latency_s=time.perf_counter() - t0,
        )

    def describe(self) -> dict:
        """Digest du modèle (N5) — au mieux, sans faire échouer la campagne."""
        try:
            req = urllib.request.Request(f"{self.host}/api/tags")
            with urllib.request.urlopen(req, timeout=10) as r:
                tags = json.loads(r.read().decode("utf-8")).get("models", [])
            for m in tags:
                if m.get("name") == self.model or m.get("model") == self.model:
                    return {"digest": m.get("digest"), "details": m.get("details")}
        except Exception as e:  # noqa: BLE001
            return {"digest": None, "erreur": str(e)}
        return {"digest": None}


class OpenAICompatClient(_RetryMixin):
    """Toute API /chat/completions compatible OpenAI (Groq, OpenRouter, vLLM…)."""

    def __init__(self, model: str, base_url: str, api_key: str, temperature: float,
                 max_tokens: int, timeout_s: float):
        if not api_key:
            raise ValueError("OPENAI_COMPAT_API_KEY manquante (à mettre dans .env, jamais dans le dépôt)")
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.temperature, self.max_tokens, self.timeout_s = temperature, max_tokens, timeout_s

    def chat(self, messages: list[dict], *, seed: int, ctx: dict | None = None) -> LLMResponse:
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, "seed": seed}
        t0 = time.perf_counter()
        data = self._with_retry(lambda: _post_json(
            f"{self.base_url}/chat/completions", payload,
            {"Authorization": f"Bearer {self.api_key}"}, self.timeout_s))
        usage = data.get("usage", {}) or {}
        return LLMResponse(
            content=data["choices"][0]["message"].get("content", "") or "",
            tokens_in=int(usage.get("prompt_tokens", 0) or 0),
            tokens_out=int(usage.get("completion_tokens", 0) or 0),
            latency_s=time.perf_counter() - t0,
        )

    def describe(self) -> dict:
        return {"base_url": self.base_url}


class MockClient:
    """LLM factice et déterministe pour tester le pipeline sans modèle.

    Il « triche » en lisant la réponse attendue de la tâche (ctx['task']) : il ne sert
    QU'À vérifier la plomberie (routage, pannes, journalisation, analyse), jamais à mesurer.
    """

    def __init__(self, p_correct: float = 0.8):
        self.p_correct = p_correct

    @staticmethod
    def _tok(text: str) -> int:
        return max(1, len(text) // 4)

    def _answer(self, task: dict, rng: random.Random) -> str:
        ok = rng.random() < self.p_correct
        if task["type"] == "code":
            sol = task["reference_solution"]
            if not ok:
                sol = sol.replace("return", "return None #", 1)
            return f"```python\n{sol}\n```"
        if task["type"] == "extraction":
            exp = dict(task["expected"])
            if not ok:
                k = sorted(exp)[0]
                exp[k] = "inconnu"
            return json.dumps(exp, ensure_ascii=False)
        val = float(task["expected"])
        return f"{val if ok else val + 7:g}"

    def chat(self, messages: list[dict], *, seed: int, ctx: dict | None = None) -> LLMResponse:
        ctx = ctx or {}
        role, topo, task = ctx.get("role"), ctx.get("topology"), ctx.get("task", {})
        rng = random.Random(seed)
        prompt = messages[-1]["content"]
        if role == "superviseur":
            visited = ctx.get("visited", [])
            nxt = next((r for r in ("analyste", "solveur", "verificateur") if r not in visited), "FIN")
            out = f"SUIVANT: {nxt}\nCONSIGNE: fais ta part."
        elif role == "analyste":
            out = "Analyse : données identifiées, format de réponse noté."
            if topo == "pair_a_pair":
                out += "\nDEST: solveur"
        elif role == "solveur":
            out = f"Solution proposée.\nRÉPONSE: {self._answer(task, rng)}"
            if topo == "pair_a_pair":
                out += "\nDEST: verificateur"
        else:  # verificateur : reprend la dernière réponse visible, sinon tente seul
            found = re.findall(r"RÉPONSE:\s*(.+?)(?:\nDEST:|\Z)", prompt, flags=re.S)
            ans = found[-1].strip() if found else self._answer(task, random.Random(seed + 1))
            out = f"Vérifié.\nFINAL: {ans}"
        return LLMResponse(out, self._tok(prompt), self._tok(out), 0.0)

    def describe(self) -> dict:
        return {"mock": True, "p_correct": self.p_correct}


def make_llm(cfg: dict):
    m = cfg["model"]
    backend = m["backend"]
    if backend == "ollama":
        return OllamaClient(m["name"], os.getenv("OLLAMA_HOST", m.get("host", "http://localhost:11434")),
                            m["temperature"], m["num_ctx"], m["max_tokens"], m["timeout_s"])
    if backend == "openai_compat":
        return OpenAICompatClient(m["name"], os.getenv("OPENAI_COMPAT_BASE_URL", ""),
                                  os.getenv("OPENAI_COMPAT_API_KEY", ""),
                                  m["temperature"], m["max_tokens"], m["timeout_s"])
    if backend == "mock":
        return MockClient()
    raise ValueError(f"backend inconnu : {backend}")


def call_seed(base_seed: int, run_key: str, step: int, role: str) -> int:
    """Graine par appel : reproductible, mais différente entre répétitions (clé de run)."""
    return stable_int(base_seed, run_key, step, role)
