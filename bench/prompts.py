"""Prompts des agents.

F2 : les rôles (analyste, solveur, vérificateur) et leurs prompts de base sont IDENTIQUES
dans les 3 topologies. Seule la consigne de coordination (à qui parler, quand conclure) change.
Le superviseur n'existe que dans la topologie « superviseur » : c'est le mécanisme de
coordination lui-même, et son coût en jetons est compté.
"""
from __future__ import annotations

WORKERS = ("analyste", "solveur", "verificateur")

COMMON = (
    "Tu fais partie d'une équipe de trois agents (analyste, solveur, verificateur) "
    "qui résout une tâche. Sois bref et précis. Réponds en français."
)

FINAL_FORMAT = (
    "Format de la réponse finale : une ligne qui commence par 'FINAL:' suivie de la réponse. "
    "Calcul : un nombre seul (point décimal). Extraction : un objet JSON sur une ligne. "
    "Code : 'FINAL:' puis un bloc ```python``` contenant la fonction complète."
)

ROLES = {
    "analyste": (
        "Rôle : ANALYSTE. Identifie les données utiles, le format de réponse attendu et les "
        "étapes de résolution. Ne donne pas la réponse finale."
    ),
    "solveur": (
        "Rôle : SOLVEUR. Produis la solution complète. Calcul : montre le calcul en une ou deux "
        "lignes puis écris 'RÉPONSE: <nombre>'. Extraction : 'RÉPONSE: <json>'. "
        "Code : 'RÉPONSE:' suivi d'un bloc ```python``` avec la fonction demandée."
    ),
    "verificateur": (
        "Rôle : VERIFICATEUR. Vérifie la solution proposée (recalcule, relis le code, contrôle le "
        "format) et corrige-la si nécessaire."
    ),
    "superviseur": (
        "Rôle : SUPERVISEUR. Tu ne résous pas la tâche toi-même. Tu décides quel agent travaille "
        "ensuite (analyste, solveur ou verificateur) et tu lui donnes une consigne courte."
    ),
}

COORDINATION = {
    "sequentiel": {
        "analyste": "Ton message sera transmis au solveur.",
        "solveur": "Ton message sera transmis au verificateur.",
        "verificateur": "Tu es le dernier agent : termine obligatoirement par la réponse finale. "
                        + FINAL_FORMAT,
    },
    "superviseur": {
        "analyste": "Tu rends compte au superviseur.",
        "solveur": "Tu rends compte au superviseur.",
        "verificateur": "Tu rends compte au superviseur. Si la solution est correcte (ou corrigée), "
                        "termine par la réponse finale. " + FINAL_FORMAT,
        "superviseur": "Réponds exactement sur deux lignes :\nSUIVANT: <analyste|solveur|verificateur|FIN>\n"
                       "CONSIGNE: <consigne courte>\nChoisis FIN seulement quand une ligne 'FINAL:' "
                       "vérifiée existe dans la conversation.",
    },
    "pair_a_pair": {
        "analyste": "Tu peux t'adresser directement au solveur ou au verificateur. Termine ton message "
                    "par une ligne 'DEST: <solveur|verificateur>'. N'écris jamais de ligne 'FINAL:'.",
        **{r: ("Tu peux t'adresser directement à n'importe quel autre agent. Termine ton message SOIT "
               "par une ligne 'DEST: <analyste|solveur|verificateur>' pour passer la main, SOIT, si la "
               "tâche est résolue ET vérifiée, par la réponse finale, sans ligne DEST. " + FINAL_FORMAT)
           for r in ("solveur", "verificateur")},
    },
}


def system_prompt(role: str, topology: str) -> str:
    return f"{COMMON}\n\n{ROLES[role]}\n\n{COORDINATION[topology][role]}"


def user_prompt(task: dict, visible: list[dict]) -> str:
    lines = [f"TÂCHE ({task['type']}) :\n{task['prompt']}", "", "MESSAGES REÇUS :"]
    if not visible:
        lines.append("(aucun)")
    for m in visible:
        body = m["content"].strip() or f"[aucune réponse de {m['sender']} : agent indisponible]"
        lines.append(f"--- {m['sender']} -> {m.get('receiver') or '?'} ---\n{body}")
    return "\n".join(lines)
