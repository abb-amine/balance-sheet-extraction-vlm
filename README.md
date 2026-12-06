# Balance Sheet Extraction with a Vision Language Model

**Extraction structurée de données comptables depuis des bilans scannés, à l'aide d'un
modèle vision-langage exécuté 100 % en local.**

| Indicateur (64 montants annotés) | Valeur |
|---|---|
| Exactitude des champs — sortie brute du VLM | **82,8 %** (F1 90,6 %) |
| Exactitude des champs — après validation et réparation arithmétique | **95,3 %** (F1 97,6 %) |
| Contrôles comptables réussis après réparation | **45 / 49** (3 non applicables, 1 échec *inhérent au document*) |
| Montants inventés / montants manquants | **0 / 0** |
| Appels VLM | 192 (64 cellules × 3 rendus), 1,37 s par appel |
| Temps GPU par bilan | ~4,4 min |
| Coût par bilan | **0 €** — aucune donnée ne quitte la machine |

> Rapport d'évaluation complet (méthodologie, ablation, analyse d'erreurs, cadre de
> confidentialité) : [`report/EVALUATION_REPORT.md`](report/EVALUATION_REPORT.md).

---

## 1. Contexte

Les bilans sont fréquemment disponibles sous forme de **scans numérisés** : pointillés
d'impression, encre pâle, chiffres partiellement effacés, tableaux aux traits
imparfaits, cellules fusionnées. L'OCR conventionnel y perd des montants de façon
silencieuse — un montant erroné qui traverse une liasse fiscale sans déclencher
la moindre alerte.

Ce projet industrialise une lecture **fiable et vérifiable** de ce type de document :

* **aucun appel cloud** — le modèle tourne sur la machine du poste ;
* **aucune valeur inventée** — une cellule illisible reste `null` et part en revue
  humaine ;
* **auto-vérification** — la redondance comptable du bilan (sous-totaux, totaux,
  équilibre actif/passif) est exploitée pour contrôler et corriger l'extraction ;
* **traçabilité** — chaque montant conserve sa provenance, sa confiance et son
  journal d'extraction.

Document de démonstration : `bilan_group_4.pdf`, un bilan **CGNC modèle Normal**
(comptabilité marocaine) de 2 pages, imprimé en pointillés.

## 2. Principe : une valeur, une question

La difficulté n'est pas le modèle, mais **la granularité de la question posée**.
L'architecture retenue sépare deux compétences :

1. **OpenCV localise, il ne transcrit pas.** Détection des bandes de lignes, des
   limites réelles de colonnes, découpe des cellules, mesure de la quantité d'encre
   pour décider *vide / non vide* (160 des 224 cellules sont vides et ne sont jamais
   envoyées au modèle).
2. **Le VLM transcrit, mais une seule valeur à la fois**, sur une image qui ne
   contient qu'un nombre, avec vote majoritaire sur 3 rendus (niveaux de gris,
   binarisation d'Otsu, seuillage adaptatif).

Les erreurs de structure — mauvaise ligne, mauvaise colonne, case vide imaginée —
sont ainsi **éliminées par construction**, et non par prompt.

Enchaîner les deux couches plus la validation comptable fait passer l'exactitude de
65,6 % à 95,3 % à modèle identique.

## 3. Résultats par architecture

Même modèle, mêmes données :

| Architecture | Appels VLM | Exactitude champs | F1 | Lignes exactes | Valeurs inventées | Montants manquants |
|---|---|---|---|---|---|---|
| Par blocs (5 à 9 lignes / image) | 27 | 65,6 % | 71,2 % | 13/26 | **12** | **17** |
| Par lignes (1 ligne / image) | 77 | 39,1 % | 54,9 % | 5/26 | 2 | **37** |
| Par cellule, 1 rendu | 64 | 78,1 % | 87,7 % | 14/26 | 0 | 1 |
| Par cellule, 3 rendus + vote | 192 | 82,8 % | 90,6 % | 17/26 | 0 | 0 |
| **Par cellule + réparation arithmétique** | 192 | **95,3 %** | **97,6 %** | **23/26** | 0 | 0 |

La lecture « par blocs » est la plus rapide mais la plus dangereuse : 12 montants
inventés et 17 absents, c'est-à-dire un JSON qui se dit complet tout en étant faux.

## 4. Installation

```bash
pip install -r requirements.txt

# moteur d'inférence local (hors pip)
#   Windows : https://ollama.com/download
#   puis :   ollama pull qwen2.5vl:7b
```

> **Note Windows** : le port `11434` d'Ollama tombe dans la plage d'exclusion
> `11370–11469` de Windows. Le serveur est donc lancé sur `11500` :
> ```powershell
> $env:OLLAMA_HOST='127.0.0.1:11500'
> Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList 'serve' -WindowStyle Hidden
> ```

**Configuration de référence mesurée** : `qwen2.5vl:7b` (Q4_K_M, 5,97 Go sur disque)
via Ollama 0.40.10, sur un RTX 4060 Laptop (8 Go de VRAM, 6,78 Go utilisés).
Un modèle dense 7B quantifié Q4 est le plus grand qui tienne dans 8 Go avec une
marge opérationnelle acceptable ; un MoE de 30 Md paramètres ne rentre pas.

## 5. Utilisation

```bash
cd balance-sheet-extraction-vlm

# 1. Prétraitement : PDF -> PNG 300 DPI, niveaux de gris, redressement, crops
python -m src.preprocess --pdf data/raw/bilan_group_4.pdf --dpi 300

# 2. Géométrie : bandes de lignes, puis grille de cellules (224 cellules)
python -m src.rows
python -m src.cells

# 3. Extraction VLM, une cellule (un nombre) par appel, 3 rendus voters
python -m src.extract_cells --model qwen2.5vl:7b --host http://127.0.0.1:11500 \
                             --out bilan_group_4 --no-rebuild-cells

# 4. Validation comptable (sans annotation)
python -m src.validate --input output/bilan_group_4.raw.json

# 5. Réparation arithmétique (redondance comptable)
python -m src.repair --input output/bilan_group_4.raw.json --run output/bilan_group_4.run.json \
                     --out output/bilan_group_4.json

# 6. Validation + évaluation sur l'échantillon annoté
python -m src.validate --input output/bilan_group_4.json
python -m src.evaluate --gt annotations/bilan_group_4.gt.json \
                       --pred output/bilan_group_4.json --out output/bilan_group_4.metrics.json
```

Si le moteur local s'arrête en cours de route, l'extraction **reprend là où elle
s'est arrêtée** : les cellules déjà lues sont réutilisées, seules les cellules
manquantes sont réinterrogées.

```bash
python -m src.extract_cells --model qwen2.5vl:7b --host http://127.0.0.1:11500 \
                             --out bilan_group_4 --no-rebuild-cells \
                             --resume output/bilan_group_4.run.json
```

### Approches comparées (même modèle, mêmes données)

```bash
# extraction par blocs de plusieurs lignes
python -m src.extract       --model qwen2.5vl:7b --host http://127.0.0.1:11500 --out bilan_group_4_block_7b
# extraction ligne par ligne
python -m src.extract_rows  --model qwen2.5vl:7b --host http://127.0.0.1:11500 --out bilan_group_4_rows_7b --no-rebuild-crops
# extraction cellule par cellule, un seul rendu
python -m src.extract_cells --model qwen2.5vl:7b --host http://127.0.0.1:11500 --out bilan_group_4_cells_7b --no-rebuild-cells
```

## 6. Architecture du dépôt

```
.
├── annotations/                     # vérité terrain annotée (64 montants) + script de construction
├── data/
│   ├── raw/                         # document source (PDF)
│   ├── pages/                       # PNG 300 DPI (une par page)
│   ├── crops/                       # en-tête, rubriques, zoom identifiant fiscal
│   ├── cells/                       # 224 crops de cellules + 3 rendus par cellule
│   └── rows/                        # bandes de lignes détectées
├── output/
│   ├── bilan_group_4.json           # ⭐ résultat final : bilan extrait et réparé
│   ├── bilan_group_4.raw.json       # sortie brute du VLM
│   ├── bilan_group_4.run.json       # journal d'extraction (traçabilité)
│   ├── bilan_group_4.metrics.json   # métriques vs annotation
│   ├── bilan_group_4.validation.json  # contrôles comptables
│   ├── bilan_group_4.reparation.json  # journal des corrections
│   ├── comparaison/                 # runs : blocs / lignes / cellule simple
│   └── debug/                       # runs écartés (600 px, 3B, débogage)
├── report/
│   └── EVALUATION_REPORT.md         # ⭐ rapport d'évaluation complet
├── src/
│   ├── canonical.py                 # canevas CGNC des lignes du bilan
│   ├── schema.py                    # schéma JSON (Pydantic + JSON Schema VLM)
│   ├── prompts.py                   # prompts système / cellule / métadonnées
│   ├── vlm.py                       # client Ollama ou OpenAI-compatible
│   ├── preprocess.py                # PDF -> images + crops
│   ├── rows.py                      # détection des bandes de lignes
│   ├── cells.py                     # détection de la grille de cellules
│   ├── variants.py                  # rendus multiples + vote
│   ├── extract.py                   # extraction par bloc
│   ├── extract_rows.py              # extraction ligne par ligne
│   ├── extract_cells.py             # extraction cellule par cellule (retenu)
│   ├── repair.py                    # réparation arithmétique
│   ├── validate.py                  # contrôles comptables
│   └── evaluate.py                  # métriques vs annotation
├── requirements.txt
└── README.md
```

## 7. Schéma de sortie

```json
{
  "document": {
    "fichier": "bilan_group_4.pdf",
    "raison_sociale": "GHALINA RENT CAR",
    "identifiant_fiscal": "52522728",
    "exercice_debut": "2024-01-01",
    "exercice_fin": "2024-12-31",
    "modele": "Normal",
    "unite": "MAD",
    "nb_pages": 2
  },
  "actif": [
    {
      "id": "actif.A",
      "cote": "ACTIF",
      "rubrique": "A",
      "poste": "IMMOBILISATIONS EN NON VALEURS (A)",
      "brut": 43215.0,
      "amortissements": 11541.59,
      "montant_net_n": 31673.41,
      "montant_net_n1": 10748.17,
      "est_section": true, "est_total": true, "fusionne": false,
      "source": "vlm:ollama:qwen2.5vl:7b:cell",
      "confiance": 0.97,
      "avertissements": []
    }
  ],
  "passif": [ "…" ]
}
```

Le JSON est **auto-descriptif et exécutable** : les drapeaux structurels
(`est_section`, `est_total`, `fusionne`, `total_de`) permettent à `src/validate.py`
de contrôler le bilan **sans annotation**, et à un tiers d'écrire ses propres
contrôles. Chaque montant porte sa provenance (`source`), sa confiance
(`confiance`) et ses alertes (`avertissements`).

## 8. Validation et réparation

Quatre niveaux de contrôle, du plus local au plus global :

1. **Intra-ligne** — `Net (N) = Brut (N) − Amortissements (N)` pour chaque ligne d'actif.
2. **Intra-rubrique** — le montant imprimé sur l'en-tête de rubrique est la somme
   des lignes feuilles.
3. **Inter-rubriques** — `TOTAL I = Σ rubriques`, `TOTAL II = Σ rubriques`,
   `TOTAL III = trésorerie`, `TOTAL GENERAL = I + II + III`.
4. **Équilibre du bilan** — `TOTAL GENERAL ACTIF = TOTAL GENERAL PASSIF`, pour
   chaque exercice.

49 contrôles sont appliqués à tout bilan extrait, **sans annotation** : c'est ce qui
permet de faire tourner la chaîne sur n'importe quel bilan d'un dossier client.

Quand un contrôle est violé, la question posée n'est pas « quelle valeur corriger ? »
mais « **laquelle des cellules de l'équation est fausse ?** ». Le moteur classe les
candidats par rang structurel (ligne de détail → en-tête de rubrique → total
général), départage à rang égal par le score de fiabilité de la lecture, rejette les
corrections invraisemblables (écart d'édition > 3, invention de signe) et **s'abstient**
— en journalisant l'abstention — si aucune correction n'est plausible.

## 9. Limites connues

* Les **3 erreurs résiduelles** portent sur des montants dont la valeur correcte n'est
  pas identifiable par la seule redondance comptable : 2 font partie d'une équation
  sur-déterminée par le bas (les erreurs se compensent exactement), 1 est hors
  contrôle (poste mémo). Elles relèvent de la revue humaine.
* Le document de démonstration est **lui-même incohérent** sur N-1 :
  `TOTAL GENERAL ACTIF = 1 467 808,70` contre `TOTAL GENERAL PASSIF = 1 426 960,30`,
  soit un écart de **40 848,40 MAD** présent dans le scan d'origine. Un système de
  contrôle doit le signaler **sans le corriger** : le corriger reviendrait à inventer
  un montant.
* La **stabilité du moteur local** est une contrainte réelle : l'extraction a été
  interrompue 3 fois pendant la campagne. Le journal d'extraction est donc conçu
  comme **reprenable** (`--resume`), chaque cellule est indépendante, et le moteur de
  réparation tolère les cellules manquantes.
* Le canevas CGNC (`src/canonical.py`) est **spécifique au formulaire « Modèle
  Normal »**. La généralisation à d'autres modèles de bilans suppose de refaire ce
  référentiel ; la géométrie, la lecture cellule par cellule, le vote, la réparation
  et les contrôles sont réutilisables tels quels.

## 10. Confidentialité et cadre d'usage

Le traitement est **local de bout en bout** : le document n'est jamais transmis à un
tiers, le journal d'extraction complet (image, prompt, réponse brute, version du
modèle, horodatage) est conservé localement pour la durée du dossier, et l'ensemble
des contrôles est déterministe et auditable.

Dans un contexte de données personnelles ou de secret professionnel, un second avis
sur une API cloud ne peut être envisagé que sur **image pseudonymisée** (postes et
montants masqués, sans raison sociale ni identifiant fiscal). La règle applicable
reste : *le VLM propose, la comptabilité dispose.* Le JSON produit est une aide à la
saisie assistée, pas une pièce comptable.

## 11. Données et licence

Le document `data/raw/bilan_group_4.pdf` est un **exemple de démonstration** issu
d'un dépôt public. L'annotation `annotations/bilan_group_4.gt.json` (64 montants
transcrits manuellement et recoupés arithmétiquement) sert **uniquement** à l'évaluation :
le pipeline de production ne l'utilise à aucun moment.

Code, modèles de prompts et annotation sont mis à disposition pour reuse et
adaptation à d'autres formulaires de bilans.
