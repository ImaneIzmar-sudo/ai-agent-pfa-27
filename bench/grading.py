"""Extraction de la réponse finale et correction automatique (F3).

Trois correcteurs :
- numeric    : premier nombre de la réponse, comparé avec une tolérance ;
- extraction : objet JSON, champ par champ (texte normalisé, nombres en flottant) ;
- code       : la fonction est exécutée contre des tests dans un sous-processus isolé.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

FINAL_SPLIT = re.compile(r"FINAL\s*:\s*", re.I)


def extract_final(messages: list[dict]) -> tuple[str, str]:
    """(réponse, source). Source : 'final' | 'repli_solveur' | 'vide'."""
    for m in reversed(messages):
        parts = FINAL_SPLIT.split(m.get("content") or "")
        if len(parts) > 1:
            return parts[-1].strip(), "final"
    for m in reversed(messages):
        if m["sender"] == "solveur" and (m.get("content") or "").strip():
            txt = m["content"]
            if "RÉPONSE:" in txt:
                txt = txt.rsplit("RÉPONSE:", 1)[-1]
            return txt.strip(), "repli_solveur"
    return "", "vide"


# --- numeric -------------------------------------------------------------------------
_NUM = re.compile(r"-?\d+(?:[  ]\d{3})*(?:[.,]\d+)?")


def parse_number(text: str) -> float | None:
    m = _NUM.search(text or "")
    if not m:
        return None
    raw = m.group(0).replace(" ", "").replace(" ", "").replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def grade_numeric(answer: str, task: dict) -> dict:
    val = parse_number(answer)
    exp = float(task["expected"])
    tol_abs = float(task.get("tolerance_abs", 0.01))
    tol_rel = float(task.get("tolerance_rel", 0.0))
    ok = val is not None and abs(val - exp) <= max(tol_abs, tol_rel * abs(exp))
    return {"success": bool(ok), "score": 1.0 if ok else 0.0, "parsed": val}


# --- extraction ----------------------------------------------------------------------
def _norm(v) -> str | float:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return float(v)
    s = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode()
    s = re.sub(r"\s+", " ", s.strip().lower())
    num = parse_number(s)
    if num is not None and re.fullmatch(r"[-\d\s.,€$dhmad]*", s):
        return num
    return s


def parse_json_object(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def grade_extraction(answer: str, task: dict) -> dict:
    obj = parse_json_object(answer)
    exp = task["expected"]
    if obj is None:
        return {"success": False, "score": 0.0, "parsed": None}
    obj_n = {str(k).lower(): v for k, v in obj.items()}
    hits = 0
    for k, v in exp.items():
        got = obj_n.get(k.lower())
        if got is None:
            continue
        a, b = _norm(got), _norm(v)
        if isinstance(a, float) and isinstance(b, float):
            hits += abs(a - b) <= 0.01
        else:
            hits += a == b
    score = hits / len(exp)
    return {"success": score == 1.0, "score": score, "parsed": obj}


# --- code ----------------------------------------------------------------------------
_HARNESS = r'''
import json, sys
ns = {}
res = {"compile": True, "passed": 0, "total": 0, "errors": []}
try:
    exec(open(sys.argv[1], encoding="utf-8").read(), ns)
except Exception as e:
    res["compile"] = False
    res["errors"].append(f"compilation: {type(e).__name__}: {e}")
tests = json.load(open(sys.argv[2], encoding="utf-8"))
res["total"] = len(tests)
if res["compile"]:
    for t in tests:
        try:
            exec(t, dict(ns))
            res["passed"] += 1
        except Exception as e:
            res["errors"].append(f"{t[:60]} -> {type(e).__name__}")
print(json.dumps(res))
'''


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.S)
    if blocks:
        return blocks[-1]
    return (text or "").strip()


def grade_code(answer: str, task: dict, timeout_s: float = 10.0) -> dict:
    """Exécute le code produit par le LLM dans un sous-processus (python -I, dossier temporaire,
    délai max). N6 : c'est une exécution locale contrôlée ; dans Docker, le conteneur isole en plus."""
    code = extract_code(answer)
    tests = task["tests"]
    with tempfile.TemporaryDirectory() as d:
        sol, tst, har = Path(d, "solution.py"), Path(d, "tests.json"), Path(d, "harness.py")
        sol.write_text(code, encoding="utf-8")
        tst.write_text(json.dumps(tests), encoding="utf-8")
        har.write_text(_HARNESS, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(har), str(sol), str(tst)], cwd=d,
                               capture_output=True, text=True, timeout=timeout_s)
            res = json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            res = {"compile": True, "passed": 0, "total": len(tests), "errors": ["timeout"]}
        except Exception as e:  # noqa: BLE001
            res = {"compile": False, "passed": 0, "total": len(tests), "errors": [str(e)]}
    score = res["passed"] / max(1, res["total"])
    return {"success": score == 1.0, "score": score, "parsed": res}


GRADERS = {"numeric": grade_numeric, "extraction": grade_extraction, "code": grade_code}


def grade(task: dict, answer: str) -> dict:
    return GRADERS[task["grader"]](answer, task)
