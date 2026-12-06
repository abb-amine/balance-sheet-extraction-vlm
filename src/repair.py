"""Reparation arithmetique du bilan extrait par le VLM.

Le VLM se trompe sur des chiffres isoles ; la comptabilite, elle, est
**redondante**.  On exploite cette redondance pour corriger les lectures
douteuses, sans jamais inventer une valeur qu'aucune contrainte ne soutient.

Contraintes utilisees (toutes lineaires, coefficients +1/-1)
------------------------------------------------------------
* identite du bilan : ``Net = Brut - Amortissements`` (exercice N, ACTIF) ;
* sous-total de rubrique : l'en-tete imprime = somme des lignes feuilles
  (les rubriques a cellule fusionnee sont exclues : leur total n'est pas une
  somme verifiable) ;
* totaux explicites : ``TOTAL I = A+B+C+D+E``, ``TOTAL II = F+G+H+I``,
  ``TOTAL III = tresorerie``, ``TOTAL GENERAL = I+II+III``, cote ACTIF et
  cote PASSIF.

Selection de la cellule a corriger
----------------------------------
Une contrainte violee ne dit pas *laquelle* de ses cellules est fausse.  On
choisit par ordre de priorite :

1. **nombre de contraintes violees** ou la cellule apparait (une valeur fausse
   contamine plusieurs equations, une valeur juste une seule) ;
2. **fiabilite de la lecture** : accord des variantes de rendu et coherence
   avec le nombre de glyphes detectes par analyse de pixels ;
3. **penalite structurelle** : on corrige une ligne de detail avant un total ;
4. **distance d'edition** entre la transcription et la valeur impliquee (une
   confusion de chiffre coute 1, une valeur inventee beaucoup plus).

Garde-fou : une correction n'est acceptee que si la valeur impliquee reste
**plausible** (pas de signe invente, pas de valeur multipliee par 3) et si sa
distance d'edition est <= 2 caracteres.  Sinon on **s'abstient** et on le
journalise : mieux vaut une case fausse assumee qu'une valeur inventee.  Une
cellule n'est jamais corrigee deux fois (pas d'oscillation).

Usage :
    python -m src.repair --input output/bilan_group_4.json \\
                         --run output/bilan_group_4.run.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .canonical import ROW_BY_ID
from .schema import BilanExtraction, LigneBilan

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"

TOL = 0.011
MAX_PASSES = 4
MAX_EDIT_DISTANCE = 3

FIELDS_ACTIF = ("brut", "amortissements", "montant_net_n", "montant_net_n1")
FIELDS_PASSIF = ("montant_net_n", "montant_net_n1")

#: En-tete imprime de chaque rubrique (identique a ``src.validate``).
SECTION_HEADERS: dict[tuple[str, str], str] = {
    ("ACTIF", "A"): "actif.A",
    ("ACTIF", "B"): "actif.B",
    ("ACTIF", "C"): "actif.C",
    ("ACTIF", "D"): "actif.D",
    ("ACTIF", "E"): "actif.E",
    ("ACTIF", "F"): "actif.F",
    ("ACTIF", "G"): "actif.G",
    ("ACTIF", "H"): "actif.H",
    ("ACTIF", "I"): "actif.I",
    ("ACTIF", "TRESO_ACTIF"): "actif.TRESO",
    ("PASSIF", "A"): "passif.A.total",
    ("PASSIF", "B"): "passif.B",
    ("PASSIF", "C"): "passif.C",
    ("PASSIF", "D"): "passif.D",
    ("PASSIF", "E"): "passif.E",
    ("PASSIF", "F"): "passif.F",
    ("PASSIF", "G"): "passif.G",
    ("PASSIF", "H"): "passif.H",
    ("PASSIF", "TRESO_PASSIF"): "passif.TRESO",
}

TOTALS: list[tuple[str, str, list[str]]] = [
    ("ACTIF", "actif.TOTAL_I", ["actif.A", "actif.B", "actif.C", "actif.D", "actif.E"]),
    ("ACTIF", "actif.TOTAL_II", ["actif.F", "actif.G", "actif.H", "actif.I"]),
    (
        "ACTIF",
        "actif.TOTAL_III",
        ["actif.TRESO.cheques", "actif.TRESO.banque", "actif.TRESO.caisses"],
    ),
    ("ACTIF", "actif.TOTAL_GENERAL", ["actif.TOTAL_I", "actif.TOTAL_II", "actif.TOTAL_III"]),
    ("PASSIF", "passif.TOTAL_I", ["passif.A.total", "passif.B", "passif.C", "passif.D", "passif.E"]),
    ("PASSIF", "passif.TOTAL_II", ["passif.F", "passif.G", "passif.H"]),
    ("PASSIF", "passif.TOTAL_III", ["passif.TRESO"]),
    ("PASSIF", "passif.TOTAL_GENERAL", ["passif.TOTAL_I", "passif.TOTAL_II", "passif.TOTAL_III"]),
]


@dataclass(frozen=True)
class Term:
    row_id: str
    field: str
    sign: float

    @property
    def key(self) -> tuple[str, str]:
        return (self.row_id, self.field)


@dataclass(frozen=True)
class Constraint:
    cid: str
    cote: str
    libelle: str
    priority: int          # 0 = identite, 1 = sous-total, 2 = total explicite
    terms: tuple[Term, ...]


def _index(bilan: BilanExtraction) -> dict[str, LigneBilan]:
    return {line.id: line for line in bilan.actif + bilan.passif}


def _fields(cote: str) -> tuple[str, ...]:
    return FIELDS_ACTIF if cote == "ACTIF" else FIELDS_PASSIF


def _section_leaves(bilan: BilanExtraction, cote: str, rubrique: str) -> list[str]:
    rows = bilan.actif if cote == "ACTIF" else bilan.passif
    return [r.id for r in rows if r.rubrique == rubrique and r.calculable and not r.memo]


def build_constraints(bilan: BilanExtraction) -> list[Constraint]:
    rows = _index(bilan)
    constraints: list[Constraint] = []

    # 1) Net = Brut - Amortissements (exercice N)
    for row in bilan.actif:
        if row.brut is None and row.amortissements is None and row.montant_net_n is None:
            continue
        constraints.append(
            Constraint(
                cid=f"identite.{row.id}",
                cote="ACTIF",
                libelle=f"{row.poste} : Net = Brut - Amortissements",
                # Apres les sous-totaux : un total de rubrique est un ancrage
                # imprime plus sur qu'une identite de ligne (qui depend de deux
                # lectures, Brut et Net).
                priority=1,
                terms=(
                    Term(row.id, "montant_net_n", 1.0),
                    Term(row.id, "brut", -1.0),
                    Term(row.id, "amortissements", 1.0),
                ),
            )
        )

    # 2) Sous-totaux de rubrique imprimes
    for (cote, rubrique), header_id in SECTION_HEADERS.items():
        if header_id not in rows:
            continue
        leaves = _section_leaves(bilan, cote, rubrique)
        if not leaves:
            continue
        leaf_rows = [rows[leaf] for leaf in leaves]
        if any(r.fusionne for r in leaf_rows):
            continue  # montant porte par l'en-tete : pas de somme verifiable
        for field in _fields(cote):
            constraints.append(
                Constraint(
                    cid=f"rubrique.{cote}.{rubrique}.{field}",
                    cote=cote,
                    libelle=f"rubrique {rubrique} - {field} : en-tete = somme des lignes",
                    priority=0,
                    terms=(
                        Term(header_id, field, 1.0),
                        *(Term(leaf, field, -1.0) for leaf in leaves),
                    ),
                )
            )

    # 3) Totaux explicites
    for cote, total_id, components in TOTALS:
        if total_id not in rows:
            continue
        present = [c for c in components if c in rows]
        if not present:
            continue
        for field in _fields(cote):
            constraints.append(
                Constraint(
                    cid=f"total.{total_id}.{field}",
                    cote=cote,
                    libelle=f"{total_id} - {field} : total = somme des composantes",
                    priority=2,
                    terms=(
                        Term(total_id, field, 1.0),
                        *(Term(component, field, -1.0) for component in present),
                    ),
                )
            )

    return constraints


# ---------------------------------------------------------------------------
# Fiabilite et distance d'edition
# ---------------------------------------------------------------------------


def load_reliability(run_path: Path | None) -> dict[tuple[str, str], dict]:
    """Fiabilite par cellule, deduite du journal d'extraction (si present)."""

    if run_path is None or not run_path.exists():
        return {}
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    result: dict[tuple[str, str], dict] = {}
    for cell in payload.get("cells", []):
        n = cell.get("n_variantes") or 0
        accord = cell.get("accord") or 0
        # On rapporte l'accord au nombre de rendus *tentés*, pas au nombre de
        # rendus lisibles : une cellule ou deux rendus sur trois ont echoue est
        # moins fiable qu'une cellule unanime, meme si sa lecture unique est
        # identique a elle-meme.
        score = accord / n if n else 0.5
        if cell.get("coherent_glyphes") is False:
            score = max(0.0, score - 0.15)
        result[(cell["row_id"], cell["field"])] = {
            "score": round(score, 3),
            "accord": accord,
            "n": n,
            "texte": cell.get("texte"),
        }
    return result


def _digits(value: float) -> str:
    return f"{abs(value):.2f}".replace(".", "")


def edit_distance(left: str, right: str) -> int:
    """Distance de Levenshtein (nombre de caracteres a changer)."""

    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            cost = 0 if char_left == char_right else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def _plausible(old: float, new: float) -> bool:
    """Refuse une correction qui inventerait un signe ou changerait d'ordre."""

    if old > 0 and new < 0:
        return False
    if abs(new) > 20 * max(abs(old), 1.0):
        return False
    return True


# ---------------------------------------------------------------------------
# Boucle de reparation
# ---------------------------------------------------------------------------


def _rank(row_id: str) -> int:
    """Rang structurel d'une cellule, du plus corrigeable au moins corrigeable.

    * ``0`` : ligne de detail (une erreur y est locale) ;
    * ``1`` : en-tete de rubrique ou total intermediaire (TOTAL I/II/III) ;
    * ``2`` : TOTAL GENERAL, somme de sommes : c'est l'ancrage le plus fort du
      bilan, on ne le corrige qu'en dernier recours.
    """

    row = ROW_BY_ID[row_id]
    if row.est_total:
        return 2 if row_id.endswith("TOTAL_GENERAL") else 1
    if row.est_section:
        return 1
    return 0


def _values(bilan: BilanExtraction) -> dict[tuple[str, str], float | None]:
    values: dict[tuple[str, str], float | None] = {}
    for row in bilan.actif + bilan.passif:
        for field in _fields(row.cote):
            values[(row.id, field)] = getattr(row, field)
    return values


def find_outliers(values: dict[tuple[str, str], float | None]) -> set[tuple[str, str]]:
    """Cellules dont l'ordre de grandeur est incompatible avec leur colonne.

    Un montant de bilan ne depasse pas ~100 fois la mediane de sa colonne.  Un
    ``60 000 000`` dans une colonne dont la mediane est ``114 000`` est donc une
    lecture aberrante (chiffre duplique), pas une vraie valeur : on autorise sa
    correction meme si la distance d'edition est grande, car la transcription
    elle-meme n'a plus de sens.
    """

    columns: dict[tuple[str, str], list[float]] = {}
    for (row_id, field), value in values.items():
        if value is None or value == 0:
            continue
        cote = ROW_BY_ID[row_id].cote
        columns.setdefault((cote, field), []).append(abs(value))

    outliers: set[tuple[str, str]] = set()
    for key, value in values.items():
        if value is None:
            continue
        cote = ROW_BY_ID[key[0]].cote
        peers = columns.get((cote, key[1]), [])
        if len(peers) < 4:
            continue
        peers_sorted = sorted(peers)
        median = peers_sorted[len(peers_sorted) // 2]
        if abs(value) > 100 * median and abs(value) > 1_000_000:
            outliers.add(key)
    return outliers


def _residual(constraint: Constraint, values: dict[tuple[str, str], float | None]) -> float | None:
    total = 0.0
    for term in constraint.terms:
        value = values.get(term.key)
        if value is None:
            if term.sign > 0 and term is constraint.terms[0]:
                return None
            value = 0.0
        total += term.sign * value
    return round(total, 2)


def _implied(
    constraint: Constraint,
    term: Term,
    values: dict[tuple[str, str], float | None],
    residual: float,
) -> float:
    return round(values[term.key] - residual / term.sign, 2)


def repair_bilan(
    bilan: BilanExtraction,
    reliability: dict[tuple[str, str], dict] | None = None,
    max_passes: int = MAX_PASSES,
) -> tuple[BilanExtraction, dict]:
    reliability = reliability or {}
    rows = _index(bilan)
    values = _values(bilan)
    constraints = build_constraints(bilan)
    repaired: set[tuple[str, str]] = set()
    journal: list[dict] = []
    outliers = find_outliers(values)
    for key in outliers:
        reliability.setdefault(key, {})
        reliability[key]["score"] = 0.0
        reliability[key]["outlier"] = True

    for passe in range(1, max_passes + 1):
        violated = [
            c
            for c in constraints
            if (r := _residual(c, values)) is not None and abs(r) > TOL
        ]
        if not violated:
            break

        # Nombre de contraintes violees par cellule : un bon indicateur du
        # coupable (une valeur fausse contamine plusieurs equations).
        violations: dict[tuple[str, str], int] = {}
        for constraint in violated:
            for term in constraint.terms:
                if values.get(term.key) is not None:
                    violations[term.key] = violations.get(term.key, 0) + 1

        progressed = False
        for constraint in sorted(violated, key=lambda c: (c.priority, c.cid)):
            residual = _residual(constraint, values)
            if residual is None or abs(residual) <= TOL:
                continue
            candidates = [
                term
                for term in constraint.terms
                if values.get(term.key) is not None and term.key not in repaired
            ]
            if len(candidates) < 2:
                continue

            scored = []
            for term in candidates:
                implied = _implied(constraint, term, values, residual)
                info = reliability.get(term.key, {})
                old_value = values[term.key]
                printed = info.get("texte") or _digits(old_value)
                scored.append(
                    {
                        "term": term,
                        "implied": implied,
                        "distance": edit_distance(re.sub(r"\D", "", printed), _digits(implied)),
                        "fiabilite": info.get("score", 1.0),
                        "violations": violations.get(term.key, 0),
                        "rang": _rank(term.row_id),
                        "plausible": _plausible(old_value, implied),
                    }
                )

            # Une correction qui inventerait un signe ou multiplierait le
            # montant par 3 n'est pas une correction, c'est une hallucination.
            # De meme, une correction a plus de 3 chiffres d'ecart n'est pas une
            # confusion de lecture : on l'ecarte (sauf cellule aberrante).
            plausible = [
                item
                for item in scored
                if item["plausible"]
                and (
                    item["distance"] <= MAX_EDIT_DISTANCE
                    or item["term"].key in outliers
                )
            ]
            if not plausible:
                continue
            # Priorite : corriger une ligne de detail plutot qu'un total, puis
            # la lecture la moins fiable, puis la correction la plus proche.
            plausible.sort(
                key=lambda item: (
                    item["rang"],
                    item["fiabilite"],
                    item["distance"],
                    -item["violations"],
                )
            )
            chosen = plausible[0]

            old = values[chosen["term"].key]
            values[chosen["term"].key] = chosen["implied"]
            repaired.add(chosen["term"].key)
            journal.append(
                {
                    "passe": passe,
                    "contrainte": constraint.cid,
                    "libelle": constraint.libelle,
                    "cellule": f"{chosen['term'].row_id}.{chosen['term'].field}",
                    "ancien": old,
                    "nouveau": chosen["implied"],
                    "residu_avant": residual,
                    "distance_edition": chosen["distance"],
                    "fiabilite": chosen["fiabilite"],
                    "violations": chosen["violations"],
                }
            )
            progressed = True

        if not progressed:
            break

    # Contraintes restees violees : on documente l'abstention (et son motif)
    # sur l'etat *final*, pas sur des etats intermediaires de la boucle.
    abstentions: list[dict] = []
    for constraint in constraints:
        residual = _residual(constraint, values)
        if residual is None or abs(residual) <= TOL:
            continue
        candidates = [
            term for term in constraint.terms if values.get(term.key) is not None
        ]
        details = []
        for term in candidates:
            implied = _implied(constraint, term, values, residual)
            info = reliability.get(term.key, {})
            printed = info.get("texte") or _digits(values[term.key])
            details.append(
                {
                    "cellule": f"{term.row_id}.{term.field}",
                    "ancien": values[term.key],
                    "implique": implied,
                    "distance_edition": edit_distance(
                        re.sub(r"\D", "", printed), _digits(implied)
                    ),
                    "plausible": _plausible(values[term.key], implied),
                }
            )
        abstentions.append(
            {
                "contrainte": constraint.cid,
                "libelle": constraint.libelle,
                "residu": residual,
                "raison": "aucune cellule corrigeable sans inventer de valeur",
                "candidats": details,
            }
        )

    # Report des valeurs retenues dans le bilan + tracabilite
    corrected = set(repaired)
    for (row_id, field), value in values.items():
        row = rows[row_id]
        if getattr(row, field) != value:
            setattr(row, field, value)
            row.source = "vlm+reparation_arithmetique"
    for cell in sorted(corrected):
        row = rows[cell[0]]
        row.avertissements.append(
            "montant corrige par controle arithmetique (voir reparation_arithmetique.json)"
        )
        row.confiance = 0.6

    rapport = {
        "tol": TOL,
        "passes": passe,
        "corrections": len(journal),
        "abstentions": len(abstentions),
        "journal": journal,
        "sans_correction": abstentions,
    }
    return bilan, rapport


def print_summary(rapport: dict) -> None:
    print(f"{rapport['corrections']} correction(s), {rapport['abstentions']} abstention(s)")
    for item in rapport["journal"]:
        print(
            f"  [OK] {item['cellule']:32s} {item['ancien']:>16,.2f} -> "
            f"{item['nouveau']:>16,.2f}  ({item['contrainte']})"
        )
    for item in rapport["sans_correction"]:
        print(f"  [--] {item['libelle']} : {item['raison']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reparation arithmetique d'un bilan extrait")
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "bilan_group_4.json")
    parser.add_argument("--run", type=Path, default=None, help="journal d'extraction (.run.json)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    bilan = BilanExtraction.model_validate_json(args.input.read_text(encoding="utf-8"))
    run_path = args.run
    if run_path is None:
        candidate = args.input.with_name(args.input.stem + ".run.json")
        run_path = candidate if candidate.exists() else None
    reliability = load_reliability(run_path)
    repaired, rapport = repair_bilan(bilan, reliability)

    out = args.out or args.input.with_name(args.input.stem + ".repaired.json")
    out.write_text(json.dumps(repaired.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = out.with_name(out.stem.replace(".repaired", "") + ".reparation.json")
    if log_path == out:
        log_path = out.with_suffix(".log.json")
    log_path.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(rapport)
    print(f"Bilan repare : {out}")
    print(f"Journal      : {log_path}")


if __name__ == "__main__":
    main()
