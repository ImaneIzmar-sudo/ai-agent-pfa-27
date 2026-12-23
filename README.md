# Banc d'essai LangGraph : séquentiel, superviseur ou pair à pair ?

Projet I4 — EMSI 2026/2027. Le banc compare **trois topologies multi-agents** construites avec
les **mêmes agents et le même modèle**, avec et sans **pannes injectées**. Il mesure la réussite,
les jetons, la latence et les messages, avec des intervalles de confiance à 95 %.

![Les trois topologies comparées](docs/images/topologies.svg)

## Installation et lancement en une commande

```bash
cp .env.example .env          # facultatif : modèle, backend
make docker                   # Ollama + téléchargement du modèle + tests + campagne + analyse
```

Sans `make`, vous pouvez lancer `docker compose up --build`, mais le commit ne sera alors pas
enregistré dans les résultats.

Sans Docker (Python ≥ 3.11, avec [Ollama](https://ollama.com) lancé et `ollama pull qwen2.5:3b`) :

```bash
make install
make smoke       # 2 s, LLM factice : vérifie toute la chaîne sans modèle
make mvp         # jalon 2 : séquentiel + superviseur, 10 tâches, sans panne
make campagne    # campagne complète (F7)
```

Les résultats vont dans `results/<date>_<nom>_<commit>/` :
`manifest.json` (config, commit, versions, digest du modèle), `runs.jsonl` (une ligne par
exécution, avec tous les messages) et `analyse/` (`rapport.md`, CSV, graphiques).

Pour lire les conversations des agents : ouvrez `tools/visionneuse.html` dans un navigateur et
déposez-y `runs.jsonl` (et `tasks/taches.jsonl` pour voir l'énoncé et la réponse attendue).
Pendant une campagne, `make voir RUN=results/<dossier>` la sert avec un rechargement auto toutes les 10 s.

![La visionneuse : tableau de réussite, détail d'une exécution et conversation des agents](docs/images/visionneuse.png)

*Ici, le solveur est en panne (indisponible) et le vérificateur retrouve seul la bonne réponse.*

Pour reprendre une campagne interrompue : `python -m bench.run --resume results/<dossier> --analyze`.

## Architecture

![Architecture en couches du banc](docs/images/architecture.svg)

```
bench/
  llm.py         clients Ollama / API compatible OpenAI / mock ; jetons exacts du serveur
  prompts.py     prompts des rôles (identiques partout) + consignes de coordination
  topologies.py  les 3 graphes LangGraph, la visibilité des messages et le routage
  faults.py      injecteur de pannes déterministe : indisponible, erronee, tronquee
  grading.py     extraction de la réponse FINAL et correction automatique (nombre, JSON, code)
  run.py         boucle de campagne, journalisation (F6, N5)
  analyze.py     IC (Wilson, Student, Newcombe), tableaux A1/A2/A4, graphiques
config/campagne.yaml   tout ce qui se règle
tasks/taches.jsonl     jeu de tâches (10 pour l'instant, objectif 30)
tests/                 tests sans modèle (33)
tools/visionneuse.html lecture des exécutions et des conversations dans le navigateur
docs/                  conception détaillée (PDF) et images de ce README
```

| Topologie | Graphe | Qui voit quoi |
|---|---|---|
| `sequentiel` | analyste → solveur → vérificateur → fin | seulement le message du prédécesseur |
| `superviseur` | superviseur ⇄ {analyste, solveur, vérificateur} | tout (le superviseur centralise) |
| `pair_a_pair` | chacun choisit `DEST: x` ; seuls solveur et vérificateur concluent par `FINAL:` (un `DEST` valide l'emporte) | seulement les messages qui lui sont adressés |

Un **budget** (8 appels par défaut) empêche les boucles infinies du superviseur et du pair à pair.
Si personne n'écrit `FINAL:`, la dernière réponse du solveur est notée (`answer_source = repli_solveur`).

## Pannes

Par défaut, chaque panne touche **le solveur, une fois par exécution** : c'est le même agent dans les
trois topologies, donc la comparaison est équitable. Vous pouvez changer `targets`, `rate` et
`max_per_run` dans `config/campagne.yaml`.

- `indisponible` : aucun appel LLM ; le destinataire reçoit « agent indisponible ».
- `erronee` : la réponse est corrompue (nombres décalés, un opérateur inversé).
- `tronquee` : le message est coupé (50 % conservés par défaut).

La décision ne dépend que de (graine, exécution, rôle, étape) : mêmes pannes à chaque relance.

## Premiers résultats : campagne partielle (jalon 3)

120 exécutions : 3 topologies × 4 conditions (sans panne + 3 pannes) × 10 tâches × 1 répétition,
avec `qwen2.5:3b` en local via Ollama. Aucune erreur du modèle sur toute la campagne.

| Topologie | Réussite [IC 95 %] | Jetons / exécution | Latence | Messages |
|---|---|---|---|---|
| `sequentiel` | 20 % [10 ; 35] | 1 018 | 27,1 s | 3,0 |
| `superviseur` | 22 % [12 ; 38] | 4 022 | 64,4 s | 7,9 |
| `pair_a_pair` | 15 % [7 ; 29] | 695 | 12,7 s | 1,8 |

![Taux de réussite par topologie et par panne, avec intervalles de Wilson à 95 %](docs/images/reussite.png)

Avec 10 exécutions par case, **les intervalles de réussite se recouvrent tous** : on ne peut pas
encore conclure sur la réussite. Les différences de **coût** sont en revanche nettes : le
superviseur consomme environ **4 fois plus de jetons** que le séquentiel, pour une réussite comparable.

![Jetons consommés par exécution](docs/images/jetons.png)

<details>
<summary>Latence et nombre de messages</summary>

![Latence par exécution](docs/images/latence.png)
![Nombre de messages par exécution](docs/images/messages.png)

</details>

Cette campagne a mis en évidence des limites de conception, détaillées dans
[docs/conception_detaillee.pdf](docs/conception_detaillee.pdf) (section 11) :

- le vérificateur écrit parfois `FINAL:` suivi d'une phrase au lieu de la réponse ;
- le superviseur va presque toujours jusqu'au budget (35 exécutions sur 40) ;
- en pair à pair, l'analyste pouvait conclure dès le premier message (17 exécutions sur 40),
  d'où son faible coût. **Ce routage a été corrigé depuis** : un `DEST` valide l'emporte sur
  `FINAL`, et seuls le solveur et le vérificateur peuvent conclure. Les chiffres du pair à pair
  ci-dessus datent d'avant cette correction.

Prochaine étape : la campagne complète (3 répétitions, 360 exécutions) avec `make campagne`.

## Ajouter des tâches

Une ligne JSON par tâche dans `tasks/taches.jsonl`. Il y a trois correcteurs :

```json
{"id":"D05","type":"donnees","grader":"numeric","prompt":"...","expected":12.5,"tolerance_abs":0.01}
{"id":"E04","type":"extraction","grader":"extraction","prompt":"...","expected":{"ville":"Fes"}}
{"id":"C04","type":"code","grader":"code","prompt":"...","tests":["assert f(1)==2"],"reference_solution":"def f(x): return x+1"}
```

`make test` vérifie que chaque solution de référence passe ses tests et que chaque réponse attendue
est bien acceptée par son correcteur. Mélangez les types dans le fichier : `--limit-tasks 10` prend
les 10 premières lignes.

## Reproductibilité, sécurité

- N1 : graines fixées (une graine par appel, différente d'une répétition à l'autre). Une fois
  installées, figez les versions avec `make lock` et versionnez `requirements.lock`. Épinglez aussi
  le tag de l'image Ollama dans `.env`.
- N2 : les clés vont uniquement dans `.env`, qui est exclu par `.gitignore`.
- N3 : toutes les tâches sont fictives.
- N4 : modèle local via Ollama par défaut.
- N6 : le code généré par le LLM n'est exécuté que pour la correction, dans un sous-processus
  `python -I`, dans un dossier temporaire et avec un délai maximum.
- Le backend `mock` lit la réponse attendue : il sert **uniquement** aux tests de plomberie,
  jamais aux mesures.

## Limites connues (à discuter dans le rapport)

- Par défaut, l'unité statistique est l'exécution, et les répétitions d'une même tâche sont
  corrélées. `python -m bench.analyze <dossier> --par-tache` agrège les répétitions par tâche.
- Le superviseur ajoute des appels LLM : son coût est compté, c'est le prix de la coordination.
- Avec un GPU, Ollama n'est pas parfaitement déterministe, même à graine égale (A3 : « à la
  variabilité près »).
