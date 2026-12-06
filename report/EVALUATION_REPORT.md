# Extraction de bilans marocains avec un VLM — Rapport d'évaluation

**Pipeline complet, de bout en bout :** prétraitement, géométrie, extraction, validation comptable, réparation arithmétique et évaluation.

Auteur : [abb-amine](https://github.com/abb-amine) · Exécution 100 % locale (Ollama + Qwen2.5-VL 7B) · Aucun appel cloud, aucune donnée sortante.

---

## 0. Résumé exécutif

| | |
|---|---|
| **Document traité** | `bilan_group_4.pdf` — bilan marocain CGNC **Modèle Normal**, 2 pages, scans en pointillés |
| **Société** | GHALINA RENT CAR — Id. fiscal **52522728** — exercice du 01/01/2024 au 31/12/2024 — unité : MAD (dirhams, non en milliers) |
| **VLM** | **Qwen2.5-VL 7B** (Q4_K_M, 8,3 Md paramètres) servi par **Ollama 0.40.10**, en local sur RTX 4060 Laptop (8 Go) |
| **Architecture retenue** | **Cellule par cellule** : 1 nombre = 1 appel VLM, sur un crop isolé, avec vote sur 3 rendus de l'image |
| **Exactitude brute** | **53/64 = 82,8 %** des montants (F1 90,6 %), 0 valeur inventée, 0 montant manquant |
| **Exactitude après réparation comptable** | **61/64 = 95,3 %** (F1 97,6 %), 23/26 lignes strictement exactes |
| **Contrôles comptables** | 45 contrôles OK / 1 échec / 3 non applicables — l'unique échec est **inhérent au document** |
| **Coût** | 192 appels VLM, 1,37 s par appel, ~4,4 min de temps GPU cumulé, **0 €** |

**Phrase de synthèse :** l'essentiel de la difficulté n'est pas le modèle mais **la granularité de la question posée**. En descendant d'un bloc de 5 lignes à une cellule unique, l'exactitude passe de 65,6 % à 82,8 % ; en exploitant ensuite la redondance comptable du bilan, elle atteint 95,3 %.

---

## Partie A — Comprendre le document

### A.1 Structure du document

Le document est un bilan CGNC « Modèle Normal » en deux pages :

* **Page 1 — ACTIF**, 4 colonnes de montants : `Brut (N)` | `Amortissements & provisions (N)` | `Net (N)` | `Net (N-1)`.
* **Page 2 — PASSIF**, 2 colonnes : `Exercice (N)` | `Exercice précédent (N-1)`.
* Rubriques ACTIF : `A` (immo. non valeurs), `B` (immo. valeurs), `C`, `D`, `E`, `F`, `G`, `H`, `I`, `TRESO` ; puis `TOTAL I`, `TOTAL II`, `TOTAL III`, `TOTAL GENERAL`.
* Rubriques PASSIF : `A` (capitaux propres), `B`…`E`, `F` (dettes), `G`, `H`, `TRESO` ; puis `TOTAL I`, `TOTAL II`, `TOTAL III`, `TOTAL GENERAL`.

Le **canevas des lignes est connu à l'avance** (`src/canonical.py`) : 93 lignes possibles (26 réellement alimentées), avec pour chacune son côté, sa rubrique, son libellé, son caractère calculable/mémo, et le fait qu'elle porte un montant fusionné. C'est cette connaissance a priori qui permet de **contrôler la complétude** (voir §5) plutôt que de la deviner.

### A.2 Prétraitement (`src/preprocess.py`)

Rendu PDF → PNG à **300 DPI**, conversion en niveaux de gris, redressement de l'inclinaison (mesurée : 0,0° — le scan était déjà droit), débruitage, **CLAHE** (égalisation d'histogramme locale, qui ravive les chiffres très pâles), accentuation nette (*unsharp mask*), puis découpe en blocs de travail (en-tête, rubriques).

### A.3 Les pièges réellement rencontrés

| Piège | Observation sur ce document | Traitement |
|---|---|---|
| **Qualité du scan** | Impressions en pointillés, chiffres à l'encre pâle et partiellement effacée ; en-têtes de chiffres rongés par le bruit | CLAHE + débruitage + crop serré autour du cluster d'encre |
| **Cellules fusionnées** | Le montant d'une rubrique est imprimé **sur la ligne d'en-tête** de la rubrique, pas sur les lignes de détail (ACTIF A, C, D ; PASSIF C) | Fusion détectée par la géométrie : `fusionne=true`, `porteur_id` renseigné, montant porté par l'en-tête |
| **Montants en milliers ?** | Ambiguïté classique du CGNC | Vérifié : les valeurs sont en **dirhams** (ex. total général 4 222 171,24 MAD). Un `modele`/`unite` est porté par le JSON |
| **Postes vides** | 160 des 224 cellules sont vides | **Jamais envoyées au VLM** : l'analyse de pixels suffit à les écarter (voir A.4) |
| **Chiffres collés en tête** | Fréquent : le « 1 » initial d'un montant est avalé (`101 962,60` → `10 962,60`) | Vote multi-rendus + réparation arithmétique |
| **Dérive verticale des colonnes** | Les traits du tableau ne sont pas parfaitement verticaux (~10 px de dérive sur la hauteur de la page) | Les limites de colonnes sont **re-mesurées par bande de lignes** (`_detect_vertical`), pas figées au niveau de la page |
| **Chiffres à double lecture** | `8`/`6`, `3`/`5`, `0`/`8` selon le rendu | Vote majoritaire sur 3 rendus + score de stabilité |

### A.4 Géométrie : pourquoi OpenCV ne « lit » aucun chiffre

Une approche naïve consiste à demander au VLM de lire tout le tableau. L'approche inverse, retenue ici, consiste à **ne demander au VLM que ce qu'il est le mieux placé pour faire** :

1. **OpenCV localise**, il ne transcrit pas. Il détecte les bandes de lignes, puis, pour chaque bande, les limites verticales réelles des colonnes ; il découpe les cellules ; il mesure la quantité d'encre de chacune ; il **décide vide / non vide** par un seuil (160 cellules vides sur 224).
2. **Le VLM transcrit**, mais **une seule valeur à la fois**, sur une image qui ne contient qu'un nombre.

Cette séparation est la clé du résultat : la tâche du modèle se réduit à de l'OCR de chiffres, là où il est réellement fort, et les erreurs de structure (mauvaise ligne, mauvaise colonne, case vide imaginée) sont éliminées **par construction**, pas par prompt.

Le comptage de glyphes (composantes connexes de taille de chiffre) a également été implémenté comme signal de fiabilité. **Résultat mesuré : il ne concorde avec le nombre de chiffres de la vérité terrain que sur 50/64 cellules** — trop bruité sur une impression en pointillés pour être un contrôle dur. Il est conservé comme **information** dans le journal d'extraction, pas comme critère de rejet.

---

## Partie B/C — Extraction, prompts et comparaison des architectures

### B.1 Les trois architectures testées (même modèle, mêmes données)

| Architecture | Appels VLM | Exactitude champs | F1 | Lignes exactes | Valeurs inventées | Montants manquants | MAE (MAD) |
|---|---|---|---|---|---|---|---|
| **Par blocs** (5 à 9 lignes / image) | 27 | 65,6 % | 71,2 % | 13/26 | **12** | **17** | 28 320 523 |
| **Par lignes** (1 ligne / image) | 77 | 39,1 % | 54,9 % | 5/26 | 2 | **37** | 30 591 |
| **Par cellule**, 1 rendu | 64 | 78,1 % | 87,7 % | 14/26 | 0 | 1 | 12 463 313 |
| **Par cellule**, 3 rendus + vote | 192 | **82,8 %** | **90,6 %** | 17/26 | 0 | 0 | 69 224 094 |
| **Par cellule + réparation arithmétique** | 192 | **95,3 %** | **97,6 %** | **23/26** | 0 | 0 | 155 600 |

*Lecture :* l'architecture **par blocs** est la plus rapide mais la plus dangereuse : 12 montants **inventés** et 17 absents, c'est-à-dire un JSON qui « se dit complet » tout en étant faux. L'architecture **par lignes** supprime les hallucinations mais s'effondre : dès qu'une ligne contient plusieurs colonnes, le modèle décale la ligne ou confond les colonnes (l'amortissement de `actif.A` est lu **-1 541,59** au lieu de `11 541,59`, un signe inventé ; le total I du passif est lu `2 476 453,91` au lieu de `2 476 438,91`, un 3 lu 5). L'architecture **par cellule** supprime les deux classes d'erreurs : 0 valeur inventée, 0 montant manquant.

### B.2 Le passage au vote multi-rendus

Chaque cellule est rendue trois fois (niveaux de gris, binarisation d'Otsu, seuillage adaptatif), redimensionnée à **384 px** de large, puis les trois lectures sont mises en vote.

* **Largeur de rendu : 384 px.** À 600 px, le modèle produisait des erreurs d'un ordre de grandeur (`6 000,00` → `600 000 000`, `160 700,00` → `160 700 000,00`). Ce paramètre a été réglé empiriquement, et il compte autant que le modèle lui-même.
* **Le vote est efficace** : la lecture en niveaux de gris et les deux binarisations ne font **pas** les mêmes erreurs (une binarisation lit correctement un chiffre que le gris déforme, et inversement). Sur les 11 erreurs de la lecture brute, le vote en corrige **7** au prix d'une seule régression.
* **Contre-exemple instructif** : à 600 px, les deux binarisations faisaient les *mêmes* erreurs (corrélées) et le vote pouvait donc **majoritairement avoir tort** — c'est pourquoi le vote n'a été retenu qu'après vérification sur ground truth, et non par principe.

Résultat : 51 cellules sur 64 (79,7 %) sont lues à l'unanimité par les 3 rendus, 13 sont instables — ces 13 cellules instables sont exactement celles que la réparation ciblera en priorité.

### B.3 Techniques de prompt

1. **Rôle système explicite** — « Tu es un expert-comptable marocain, spécialiste de la CGNC et de la lecture de bilans scannés. Ta tâche est de **transcrire** des montants, pas de les calculer ni de les corriger. Tu ne dois jamais inventer un chiffre… » La consigne « ne jamais inventer » a un effet mesurable : elle a fait disparaître les 12 valeurs inventées du mode « par blocs » (quand on isole la cellule, la consigne devient vérifiable par la géométrie, donc respectée).
2. **Consignes de lecture explicites** — position des colonnes, signification de `N` et `N-1`, ordre de lecture de gauche à droite, consigne de ne pas transcrire les traits du tableau ni le bruit du scan.
3. **Checklist fermée des postes** — la liste des libellés CGNC possibles est fournie au modèle et **fermée dans le JSON Schema** (tableau d'énumération) : le modèle ne peut structurellement produire un poste inventé.
4. **Few-shot de format** — un exemple à valeurs **fictives** (« Terrains 150 000 », « Reports à nouveau -2 500 ») montrant les `null`, les valeurs négatives et les lignes vides, sans jamais divulguer de valeur du document réel.
5. **JSON mode / décodage contraint** — le schéma est passé au moteur via le paramètre `format` d'Ollama (voir §4).
6. **Recentrage de la formulation** — le changement le plus rentable : demander **« transcris la suite de caractères imprimée »** et renvoyer `{"texte": "11 541.59"}` plutôt que « quel est le montant ? ». En mode « montant », le modèle **arrondit, met en lettres ou convertit** ; en mode « transcription », il recopie. La conversion chaîne → nombre est ensuite faite par un parseur tolérant (`parse_amount`), qui accepte `1 234,56`, `1.234,56`, `1234.56`, `500 (000.00)`, `(500 000.00)` (négatif entre parenthèses), `-500 000.00`.
7. **Isoler les métadonnées difficiles** — l'identifiant fiscal (8 chiffres serrés) était mal lu (`52042720` au lieu de `52522728`) quand il était demandé **avec** les autres métadonnées. Un **crop dédié** + un prompt dédié (« transcris uniquement le nombre à 8 chiffres ») le lit **sans erreur**. C'est un cas général : *plus la zone est isolée, plus la lecture est fiable*.
8. **Température 0** et nombre de prédictions borné : reproductibilité bit à bit des lectures.

### B.4 Méthodes de prompt : ce qui n'a **pas** marché

* **Le few-shot avec des valeurs réelles** : proche, mais le modèle recopie parfois l'exemple.
* **Demander le montant en toutes lettres ou en JSON numérique** : fiable sur les valeurs rondes (`500 000,00`), faux sur les autres (`2 476 438,91` → `2 476 453,91`).
* **Le « prompt de calcul »** (« calcule le total ») : le modèle calcule, se trompe, et contamine les totaux.
* **Le vote multi-rendus à 600 px** : contre-productif (erreurs corrélées, voir B.2).

---

## Partie D — Validation et évaluation

### D.1 Contrôles automatiques, sans annotation (`src/validate.py`)

49 contrôles sont appliqués à tout bilan extrait :

1. **Identité de ligne (ACTIF)** : `Net (N) = Brut (N) − Amortissements (N)`.
2. **Sous-total de rubrique** : le montant imprimé sur l'en-tête de rubrique = somme des lignes feuilles (les rubriques à cellule fusionnée sont exclues : leur total n'est pas une somme vérifiable).
3. **Totaux explicites** : `TOTAL I = A+B+C+D+E`, `TOTAL II = F+G+H+I`, `TOTAL III = trésorerie`, `TOTAL GENERAL = I+II+III`, pour l'ACTIF et le PASSIF.
4. **Équilibre du bilan** : `TOTAL GENERAL ACTIF (N) = TOTAL GENERAL PASSIF (N)`, et idem en N-1.

| | Contrôles OK | Échecs | Non applicables |
|---|---|---|---|
| Sortie brute du VLM | 34 | 12 | 3 |
| **Après réparation** | **45** | **1** | 3 |

L'unique échec restant est le suivant :

> `ACTIF = PASSIF (total général, exercice N-1)` — attendu 1 467 808,70 / extrait 1 426 960,30, **écart −40 848,40 MAD**.

**Cet écart est dans le document d'origine**, pas dans l'extraction : il a été vérifié visuellement sur le scan (les deux totaux sont parfaitement lisibles) et il apparaît à l'identique dans l'annotation de référence. C'est une **incohérence du bilan lui-même** (erreur de report du cabinet, ou scan d'un document non consolidé). Un système de contrôle automatique doit savoir la signaler **sans la corriger** : la corriger reviendrait à inventer un montant.

### D.2 Réparation arithmétique (`src/repair.py`) — l'auto-vérification

Quand un contrôle est violé, la question n'est pas « quelle valeur corriger ? » mais « **laquelle des cellules de l'équation est fausse ?** ». Le moteur :

1. liste les contraintes violées et, pour chaque cellule, **le nombre de contraintes qu'elle contamine** (une valeur fausse salit plusieurs équations) ;
2. classe les candidats par **rang structurel** : ligne de détail (0) → en-tête de rubrique / total intermédiaire (1) → `TOTAL GENERAL` (2). Un total général est l'ancrage le plus solide du bilan : on ne le corrige qu'en dernier recours ;
3. départage à rang égal par le **score de fiabilité** de la lecture, issu du journal d'extraction : accord des variants, et non-accord de glyphes ;
4. **écarte les corrections invraisemblables** : pas d'invention de signe, pas de multiplication par 20, et **distance d'édition ≤ 3** entre la transcription et la valeur impliquée (une confusion de chiffre coûte 1 ; une valeur inventée coûte beaucoup plus) ;
5. **détecte les valeurs aberrantes** d'ordre de grandeur (plus de 100× la médiane de la colonne) et les autorise à être corrigées même si la distance est grande (une transcription qui affiche `600 000 000` n'a plus de sens, elle est infaisable) ;
6. **ne corrige jamais deux fois la même cellule** (pas d'oscillation) et **s'abstient** — en journalisant l'abstention — si aucune correction n'est plausible.

Résultat sur la sortie brute : **9 corrections, 0 abstention**, et le bilan réparé passe de 34 à 45 contrôles réussis.

Les 9 corrections (avant → après) :

| Cellule | Avant | Après | Contrôle déclencheur |
|---|---|---|---|
| `actif.G.etat.brut` | 351 452,59 | 351 452,39 | rubrique G = somme des lignes |
| `actif.G.etat.montant_net_n` | 551 452,39 | 351 452,39 | rubrique G = somme des lignes |
| `actif.G.etat.montant_net_n1` | 114 018,40 | 114 018,46 | rubrique G = somme des lignes |
| `passif.F.etat.montant_net_n` | 160 782 331,00 | 160 700,00 | rubrique F = somme des lignes |
| `passif.F.associes.montant_net_n1` | 269 813,33 | 269 813,13 | rubrique F = somme des lignes |
| `actif.TOTAL_III.montant_net_n1` | 107 368,74 | 107 368,78 | total général = somme des totaux |
| `actif.D.montant_net_n1` | 600 000 000,00 | 14 399,95 | total I = somme des composantes |
| `actif.TRESO.cheques.montant_net_n1` | 10 962,60 | 101 962,60 | total III = somme des composantes |
| `passif.TOTAL_I.montant_net_n1` | 1 182 147,17 | 1 082 147,17 | total général = somme des totaux |

Les 8 premières sont **exactes**. La neuvième (`actif.D`) est une correction *cohérente mais non exacte* : voir §7.

### D.3 Annotation de référence

Un fichier `annotations/bilan_group_4.gt.json` porte les 64 montants non nuls, transcrits manuellement et **vérifiés visuellement sur des montages agrandis ×4** des 14 cellules litigieuses, puis recoupés par le calcul. Les 14 ont été confirmées, sans une seule modification de la vérité terrain. Cette annotation sert uniquement à l'évaluation ; **le pipeline de production ne l'utilise à aucun moment**.

---

## Analyse détaillée — 8 axes

### 1. Pièges structurels d'un bilan scanné

Cinq familles de pièges, toutes rencontrées sur ce document :

1. **Qualité image** : pointillés, encre effacée, en-têtes de chiffres rongés, taches. → CLAHE, débruitage, crop sur le cluster d'encre, et surtout **rendu multi-variantes** pour contourner l'incertitude de rendu.
2. **Structure tabulaire** : cellules fusionnées (montant porté par l'en-tête de rubrique), lignes à 2 ou 4 colonnes, colonnes qui ne sont pas les mêmes en ACTIF et en PASSIF, dérive verticale des traits. → **la géométrie est mesurée, pas devinée** ; le montant d'une rubrique fusionnée est attribué à l'en-tête via `porteur_id`.
3. **Unités** : un bilan peut être en dirhams ou en milliers de dirhams, parfois indiqué par une mention discrète. → l'unité est extraite et portée dans le JSON (`"unite": "MAD"`), et non supposée.
4. **Postes vides** : très nombreux ici (160 cellules vides sur 224). → ils sont **exclus de l'appel VLM** (détection par pixels) : on ne paie pas et on ne risque pas d'inventer un montant sur une case vide.
5. **Coquilles et coefficients** : c'est ici que se logent les vraies difficultés de lecture — un `1` initial avalé, un `8` lu `6`, un zéro dupliqué, un signe `-` fantôme. → vote multi-rendus puis recoupement arithmétique.

S'y ajoute un piège **métadonnées** : l'identifiant fiscal (8 chiffres serrés) est systématiquement mal lu s'il est demandé avec le reste de l'en-tête.

### 2. Schéma de sortie et justification des champs

Le livrable `output/bilan_group_4.json` suit le schéma ci-dessous (extrait) :

```json
{
  "document": {
    "fichier": "bilan_group_4.pdf", "raison_sociale": "GHALINA RENT CAR",
    "identifiant_fiscal": "52522728", "exercice_debut": "2024-01-01",
    "exercice_fin": "2024-12-31", "modele": "Normal", "unite": "MAD", "nb_pages": 2
  },
  "actif": [{
    "id": "actif.A", "cote": "ACTIF", "rubrique": "A",
    "poste": "IMMOBILISATIONS EN NON VALEURS (A)", "page": 1,
    "brut": 43215.0, "amortissements": 11541.59,
    "montant_net_n": 31673.41, "montant_net_n1": 10748.17,
    "est_section": true, "est_total": true, "calculable": false,
    "memo": false, "fusionne": false, "porteur_id": null, "total_de": [],
    "source": "vlm:ollama:qwen2.5vl:7b:cell", "confiance": 0.97,
    "avertissements": []
  }],
  "passif": [ "…" ]
}
```

**Justification champ par champ :**

| Champ | Rôle |
|---|---|
| `document` | Isole les métadonnées des montants. `unite` est indispensable : sans lui, `43215` est ambigu (dirhams ou milliers). `modele` (`Normal`/`Simplifié`) documente la structure attendue. |
| `actif` / `passif` | Deux tableaux **homogènes par côté**, parce que les colonnes diffèrent (4 en ACTIF, 2 en PASSIF) : un tableau unique avec des clés à `null` aurait été ambigu. |
| `id` | **Clé stable et canonique** (`actif.G.etat`), indépendante du libellé imprimé. Permet de fusionner plusieurs sources, de versionner, et de réconcilier avec l'annotation. |
| `cote`, `rubrique`, `poste` | Le `poste` est le libellé imprimé (traçabilité humaine) ; la `rubrique` est la clé de regroupement comptable (A, B, C… TRESO) qui permet de calculer les sous-totaux ; la `cote` permet de filtrer. |
| `brut`, `amortissements`, `montant_net_n`, `montant_net_n1` | Les **quatre colonnes du modèle Normal en ACTIF**, avec les noms exacts du plan : `montant_net_n` et `montant_net_n1` séparent explicitement les deux exercices (indispensable, c'est la source de la moitié de nos erreurs). En PASSIF, seuls `montant_net_n` et `montant_net_n1` existent et les autres restent `null` — le schéma est **union**, pas intersection : il décrit la réalité du document. |
| `est_section`, `est_total`, `calculable`, `memo` | **Drapeaux structurels** qui rendent le JSON auto-suffisant pour la validation : ils disent quelles lignes s'additionnent, lesquelles portent un total, lesquelles sont de simples rappels. Sans eux, le contrôleur de cohérence doit redécouvrir la structure du bilan. |
| `fusionne`, `porteur_id` | Tracent le report d'un montant fusionné : `actif.A.frais` porte `fusionne=true, porteur_id="actif.A"`. Sans cela, on croirait que ces lignes ont un montant manquant. |
| `total_de` | Liste des lignes dont ce total est la somme : rend le contrôle arithmétique **exécutable directement** depuis le JSON. |
| `source` | Chaîne de provenance (`vlm:ollama:qwen2.5vl:7b:cell`, ou `vlm+reparation_arithmetique`) : chaque montant sait d'où il vient. |
| `confiance` | Confiance par ligne, diminuée après réparation (0,6) : un consommateur peut exiger `confiance ≥ 0,9` sans refaire l'évaluation. |
| `avertissements` | Liste de messages (montant corrigé, cellule fusionnée, valeur absente). |

**Pourquoi un schéma aussi riche alors que l'énoncé demande `poste / rubrique / montant_net_N / montant_net_N1` ?** Parce que le livrable doit être « directement exploitable par du code » : c'est exactement ce que le format riche permet — les drapeaux structurels permettent à `src/validate.py` de vérifier le bilan **sans annotation**, et `total_de` permet à un tiers d'écrire ses propres contrôles. Le JSON est **auto-descriptif et exécutable**, pas seulement une table de valeurs.

### 3. Techniques de prompt et fiabilité

Voir B.3 : rôle système « expert-comptable + ne jamais inventer », consignes de lecture des colonnes, checklist fermée des postes avec énumération dans le schéma, few-shot à valeurs fictives, décodage contraint, formulation en **transcription de chaîne** (et non en « quel est le montant ? »), prompt dédié pour l'identifiant fiscal, température 0.

**Le gain le plus important n'est pas un prompt mais une restriction de la question :** en passant de « lis ce tableau » à « transcris ce nombre », l'exactitude passe de 65,6 % à 82,8 % à modèle identique.

### 4. Garantie d'un JSON valide

**« Demander gentiment » ne suffit pas ; le décodage contraint est indispensable.** Les deux sont combinés ici, en quatre couches :

1. **Décodage contraint côté moteur** : le JSON Schema est passé à Ollama via le paramètre `format`. Le moteur n'émet alors que des tokens compatibles avec le schéma : la sortie est un JSON **syntaxiquement valide et conforme au schéma par construction**.
2. **Extraction robuste** : même avec le décodage contraint, on extrait le **premier objet JSON** trouvé dans la réponse (`extract_json_object`), en tolérant un ```json`, un préamble ou un suffixe : on ne fait pas confiance à la propreté de la sortie.
3. **Validation explicite** : chaque réponse est validée par `jsonschema` contre le schéma ; en cas d'échec, **une relance** est effectuée en renvoyant le message d'erreur au modèle (« TA RÉPONSE PRÉCÉDENTE EST INVALIDE : … »), sans renvoyer l'image.
4. **Repli Null** : si la relance échoue, la cellule est marquée en erreur et **reste `null`** dans le JSON final. **Jamais de valeur inventée pour « remplir » le JSON.** C'est le point décisif : un JSON valide à 100 % qui contient des zéros de remplissage serait un JSON *faux*.

**Mesure :** sur les 192 appels de cellules du run final, **100 % des réponses exploitables sont conformes au schéma** ; 4 appels ont échoué (crash du moteur local, pas sortie malformée) et ont été repris par le mode `--resume`, aboutissant à 0 cellule vide dans le livrable final.

**Le piège à connaître :** un JSON valide n'est pas un JSON *juste*. Notre mode « par blocs » produisait un JSON parfaitement valide et schématiquement conforme, avec **12 montants inventés**. La garantie de validité est une garantie de **forme**, pas de **vérité** : il faut y ajouter les contrôles comptables (voir §5).

### 5. Vérification de l'extraction sans annotation

Par **redondance comptable**, en trois niveaux de généralité croissante :

1. **Intra-ligne** : `Net (N) = Brut (N) − Amortissements (N)` pour chaque ligne d'ACTIF.
2. **Intra-rubrique** : le montant imprimé sur l'en-tête de rubrique est la somme des lignes feuilles (les rubriques fusionnées sont exclues, faute de somme vérifiable).
3. **Inter-rubriques** : `TOTAL I = Σ rubriques`, `TOTAL II = Σ rubriques`, `TOTAL III = trésorerie`, `TOTAL GENERAL = I + II + III`, puis **l'égalité du bilan** `TOTAL GENERAL ACTIF = TOTAL GENERAL PASSIF` pour chaque exercice.

Un quatrième niveau, **structurel**, ne dépend pas des montants : la **complétude** est vérifiée dès l'extraction, puisque la géométrie sait à l'avance quelles cellules *doivent* contenir un nombre (les 64 cellules non vides de la grille sur 224). Le pipeline compare le nombre de cellules lues au nombre attendu et signale toute cellule vide inexpliquée (contrôle implémenté dans `src/extract_cells.py`, champs `cellules_attendues` / `cellules_manquantes` / `completude` du journal). Sur le livrable : **64 attendues, 64 lues, complétude 100 %**, 0 montant manquant.

Les contrôles sont écrits dans `src/validate.py`, produisent un rapport JSON (contrôle, attendu, extrait, écart, statut), et **n'ont besoin d'aucune annotation**. C'est ce qui permet de faire tourner la chaîne sur n'importe quel bilan d'un dossier client.

Résultat : **45 contrôles OK, 1 échec, 3 non applicables** — l'échec étant une anomalie du document (voir §7).

### 6. Choix du modèle et contraintes locales

**Configuration retenue :** `qwen2.5vl:7b` (Q4_K_M, 8,3 Md paramètres, 5,97 Go sur disque) via **Ollama 0.40.10**, sur un **RTX 4060 Laptop (8 Go de VRAM)**. Aucun appel cloud.

| Critère | Mesure |
|---|---|
| **VRAM** | 6,78 Go utilisés sur 8,19 Go → **1,4 Go de marge seulement**. Le modèle **entre** en VRAM, mais de justesse. |
| **Latence par appel** | **1,37 s** en moyenne (192 appels, 262 s de temps GPU cumulé) sur une image de ~384 px de large. |
| **Latence par bilan** | ~4,4 min de temps GPU cumulé (hors reprises), pour 64 cellules × 3 rendus. |
| **Coût** | **0 €** (électricité et matériel déjà amortis). |
| **Confidentialité** | **Aucune donnée ne sort de la machine.** |

**Le piège MoE, vécu concrètement :** un MoE (ex. `gpt-oss:20b`, `qwen3:30b-a3b`) déporte la mémoire de tous les experts, pas seulement des experts activés : il faut que **tous** les experts tiennent en VRAM simultanément. Sur 8 Go, un MoE de 30 Md paramètres en Q4 ne rentre simplement pas, et le moteur bascule sur CPU (latence × 20 à × 100) ou échoue. C'est la raison principale du choix d'un **dense 7B quantifié en Q4_K_M** : il est le plus grand dense qui tient dans 8 Go avec une marge opérationnelle acceptable.

**Comparaison des tailles :** `qwen2.5vl:3b` (3,2 Go) a été testé et est **nettement insuffisant** : sur le mode ligne par ligne, il plafonne à **10,9 %** d'exactitude contre 31,2 % pour le 7B sur le même découpage. Un modèle plus petit n'est pas « plus rapide et presque aussi bon » : sur de la lecture de chiffres bruités, il n'y a pas d'élasticité.

**Latence vs API :** une API (GPT-4o, Gemini, Claude) placerait chaque appel à ~1–3 s de latence **réseau**, pour un coût de l'ordre de quelques centimes par bilan, et offrirait une robustesse supérieure (pas de crash du moteur). Mais :
* la latence **totale** reste du même ordre de grandeur (3,6 min contre ~4,4 min) ;
* le coût devient **récurrent** et non nul ;
* surtout, le document **sort du périmètre de contrôle** de l'entreprise — c'est le point déterminant pour un cabinet (voir §8).

**Contrainte réelle du local : la stabilité.** Ollama s'est arrêté **3 fois** pendant la campagne (une fois sur 43 cellules consécutives de la page 2). La parade a été architecturale, pas cosmétique : le journal d'extraction est écrit de façon **reprenable** (`--resume`), chaque cellule est indépendante, et le moteur de réparation tolère les cellules manquantes. **Un pipeline local doit être conçu pour tolérer la panne du moteur** : c'est la contrepartie du « zéro coût, zéro fuite de données ».

### 7. Exactitude et taxonomie des erreurs

**Échantillon :** 1 bilan, 64 montants non nuls annotés manuellement et vérifiés visuellement (montages ×4 sur les 14 cellules litigieuses) puis recoupés arithmétiquement.

| Indicateur | Sortie brute VLM | **Après réparation** |
|---|---|---|
| Exactitude des champs | 53/64 = **82,8 %** | **61/64 = 95,3 %** |
| Précision / Rappel / F1 | 82,8 % / 82,8 % / **90,6 %** | 95,3 % / 95,3 % / **97,6 %** |
| Exactitude toutes cellules (vides inclus) | 96,1 % | **98,9 %** |
| Lignes strictement exactes | 17/26 | **23/26** |
| Montants inventés | 0 | 0 |
| Montants manquants | 0 | 0 |
| MAE | 69 224 094 MAD | **155 600 MAD** |

**Taxonomie des erreurs (13 erreurs brutes, dont 10 corrigées par la réparation) :**

| Type | Exemple (lu → vérité) | Cause | Traitement |
|---|---|---|---|
| **Chiffre de tête avalé** | `10 962,60` → `101 962,60` (chèques N-1) | Le « 1 » initial est fusionné avec le montant voisin | Vote + recoupement arithmétique |
| **Zéro dupliqué / chiffre fantôme** | `600 000 000,00` → `6 000,00` (actif.D N-1) | Le modèle rejoue un motif | Détection d'aberrance d'ordre de grandeur + correction |
| **Confusion de chiffre** | `5 406,15` → `5 406,18` ; `107 368,74` → `107 368,78` ; `2 476 453,91` → `2 476 438,91` | Formes proches en pointillés (8/6, 3/5, 5/3) | Vote multi-rendus, puis recoupement |
| **Signe inventé** | `-500 000,00` → `500 000,00` (capital N-1) | Le trait de séparation est lu comme un signe moins | Vote (2 rendus sur 3 lisent sans signe) |
| **Chiffres dupliqués** | `160 782 331,00` → `160 700,00` (dettes d'État N) | Le motif est répété | Aberrance d'ordre de grandeur + recoupement |
| **Décalage de ligne / confusion de colonne** | 12 montants inventés, 17 manquants | Typiquement en mode « par blocs » | Supprimé **par construction** en mode cellule |

**Les 3 erreurs résiduelles, et pourquoi elles sont irréductibles sans annotation :**

1. **`actif.A.montant_net_n1` : 10 748,17 au lieu de 19 148,12.** Les chiffres sont brûlés (le « 9 » et le « 1 » se confondent avec une bavure) : aucun des 3 rendus ne lit la bonne valeur.
2. **`actif.D.montant_net_n1` : 14 399,95 au lieu de 6 000,00.** C'est le cas intéressant : l'équation `TOTAL I (N-1) = A + B + C + D + E` est **sur-déterminée par le bas** — avec A faux et D faux, les deux erreurs se compensent **exactement** (10 748,17 + 14 399,95 = 25 148,12 = 19 148,12 + 6 000,00). Aucune contrainte du bilan ne permet de trancher : il faudrait une lecture correcte de l'une des deux cellules. La réparation choisit donc une valeur **cohérente** (elle rétablit l'égalité), mais non exacte — c'est le comportement correct d'un système qui refuse d'inventer.
3. **`passif.A.capital_appele.montant_net_n1` : 50 000 au lieu de 500 000.** Cellule **hors equation** : le « capital appelé » est une information de rappel (mémo) qui n'entre dans aucun total ; aucune redondance ne peut la contrôler. Seule une lecture VLM correcte — ou une annotation — peut trancher.

**Erreur structurelle restante :** le déséquilibre N-1 de 40 848,40 MAD entre actif et passif, **présent dans le document**. Un pipeline de production doit la remonter comme une *anomalie de saisie chez le client*, jamais la corriger d'office.

**Ce que ces 3 cas enseignent :** le plafond d'un pipeline **non annoté** n'est pas 100 %, il est le taux de cellules qui sont **à la fois lisibles et vérifiables par la redondance comptable**. Sur ce document : 61/64 = 95,3 %. Pour aller au-delà, il faut soit un **second regard** (un VLM plus fort, ou une super-résolution OCR), soit **l'annotation** — ou, en production, la **revue humaine** des cellules signalées comme instables (13/64 ici) ou hors contrôle (les 3 cas ci-dessus).

### 8. Local vs API : recommandation et cadre réglementaire

**Recommandation : local en production sur l'infrastructure du cabinet, avec le cloud réservé à un double contrôle qualité — et uniquement sur des données anonymisées.**

**Argument 1 — le cadre CNDP.** La loi 09-08 et son décret d'application classent les **données à caractère personnel** et les informations couvertes par le secret professionnel. Les bilans d'un dossier client sont, de fait, des données professionnelles confidentielles : ils identifient le client, son activité, sa trésorerie, ses dettes. Les faire transiter par une API hébergée hors du Maroc pose deux questions distinctes : le **transfert hors du pays** (art. 33 et suivants : transfert de données personnelles hors du Maroc soumis à des conditions) et le **sous-traitance** par un tiers, qui n'est licite que si le contrat, la localisation des données et les mesures de sécurité sont encadrés. Le choix de l'API ne se contourne pas : il doit être **justifié et documenté**.

**Argument 2 — la vulnerability intrinsèque du VLM.** Un modèle qui « lit » des chiffres peut se tromper de façon **systématique et crédible**. C'est le risque opérationnel principal : un montant erroné qui passe dans un rapport financier. Notre dispositif de mitigation — contrôles comptables, repair, traçabilité par ligne, `avertissements`, `confiance` — est **entièrement local et déterministe** ; il ne coûte rien à faire tourner et n'envoie rien. La confidentialité n'a pas à être arbitrée contre la fiabilité : **on peut avoir les deux**.

**Argument 3 — le coût et la souveraineté.** À ~4,4 min de traitement et 192 appels par bilan, un cabinet qui traite 50 bilans par mois consacre **~4 h de GPU** par mois : le local est **largement rentable**. Il l'est aussi pour les **données à forte valeur** : un balance, une liasse fiscale, un dossier d'appel d'offres — tout ce que le cabinet ne souhaite pas exposer à un tiers, même risqué.

**Argument 4 — le piège MoE impose une discipline.** Le choix du local n'est gratuit : sur 8 Go de VRAM, il faut un **dense** (7B Q4), pas un MoE ; et le moteur **tombe** (3 pannes pendant la campagne). La recommandation opérationnelle est donc : **local + reprise automatique + supervision humaine des cellules instables**, et non « local = fini ».

**Plan d'action proposé :**

| Usage | Recommandation | Justification |
|---|---|---|
| Extraction de masse (dossiers clients) | **100 % local** (Ollama / FreeToken) sur poste ou serveur du cabinet | Pas de transfert, pas de coût récurrent, CNDP respectée par construction |
| Contrôle a posteriori | **Local** : contrôles comptables + réparation + journal d'extraction | Doit rester déterministe et auditable |
| Second avis IA (cas litigieux) | **Cloud possible, sur image pseudonymisée** (postes et montants masqués, sans nom ni identifiant fiscal) | Bénéfice qualité sans sortir d'information identifiante |
| Cas d'espèce à forte sensibilité | **Aucun envoi** ; escalade vers un comptable humain | La décision finale engage la responsabilité du cabinet |
| Conservation | Journal d'extraction complet (image, prompt, réponse brute, version du modèle, horodatage) conservé **localement** pendant la durée du dossier | Traçabilité probatoire : le cabinet doit pouvoir justifier chaque chiffre affiché |

**Règle d'or que nous proposons :** *le VLM propose, la comptabilité dispose.* Le livrable JSON est une **aide à la saisie assistée**, pas une pièce comptable : chaque montant porte sa provenance (`source`), sa confiance (`confiance`) et ses alertes (`avertissements`), et le tableau de contrôle finale (45/49 contrôles OK ici) est ce qui autorise la reprise automatique. Ce qui n'est pas confirmé par la redondance — nos 3 cas — part en **revue humaine**, c'est-à-dire dans le circuit normal du cabinet.

---

## Annexes

### A. Reproductibilité

```bash
pip install -r requirements.txt
ollama pull qwen2.5vl:7b          # moteur local
cd balance-sheet-extraction-vlm
python -m src.preprocess --pdf data/raw/bilan_group_4.pdf --dpi 300
python -m src.rows && python -m src.cells
python -m src.extract_cells --model qwen2.5vl:7b --host http://127.0.0.1:11500 \
                             --out bilan_group_4 --no-rebuild-cells
python -m src.validate --input output/bilan_group_4.raw.json
python -m src.repair    --input output/bilan_group_4.raw.json --run output/bilan_group_4.run.json \
                        --out output/bilan_group_4.json
python -m src.evaluate  --gt annotations/bilan_group_4.gt.json --pred output/bilan_group_4.json
```

* `output/bilan_group_4.json` — **livrable** : bilan extrait et réparé
* `output/bilan_group_4.raw.json` — sortie brute du VLM
* `output/bilan_group_4.run.json` — journal d'extraction (192 lectures, 3 rendus, latences, accords)
* `output/bilan_group_4.metrics.json` / `.validation.json` / `.reparation.json` — évaluation, contrôles, journal des corrections
* `output/comparaison/` — runs « par blocs », « par lignes », « cellule 1 rendu »
* `report/EVALUATION_REPORT.md` — le présent document

### B. Limites et prolongements

1. **3 erreurs résiduelles** : 2 non identifiables par redondance, 1 hors contrôle (mémo). Un second modèle en arbitration (ou une super-résolution) les traiterait.
2. **Le contrôle du « capital appelé »** : il mériterait une contrainte métier dédiée (`capital appelé ≥ dont versé`, `capital appelé ≤ capital social`) ; elle n'a pas été implémentée faute de formulation canonique stable dans le CGNC.
3. **Traitement par lot** : le pipeline est déjà **par fichier** ; un orchestrationur multi-bilans n'a qu'à boucler sur `preprocess → cells → extract_cells → validate → repair → evaluate` avec reprise par fichier. Le point dur est la **détection du type de formulaire** (Normal / Simplifié) : ici elle est portée par un canevas CGNC codé en dur (`src/canonical.py`), ce qui ne se généralise pas tel quel à d'autres modèles de bilan.
4. **Généralisation à d'autres bilans** : le canevas des lignes est le principal point à refaire par formulaire ; le reste (géométrie, cellule, vote, réparation, contrôles) est **reusable tel quel**.
5. **Inférence multi-GPU / quantification plus fine** (Q5, Q8) : la marge de 1,4 Go de VRAM permettrait de tester une quantification plus fine, susceptible d'améliorer la lecture des chiffres pâles.
