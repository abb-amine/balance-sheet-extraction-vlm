"""Controles comptables automatiques sur un bilan extrait.

Usage :
    python -m src.validate --input output/bilan_group_4.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .schema import BilanExtraction, LigneBilan

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.02


def _get(bilan: BilanExtraction, cote: str, row_id: str) -> LigneBilan | None:
    rows = bilan.actif if cote == "ACTIF" else bilan.passif
    return next((row for row in rows if row.id == row_id), None)


def _value(bilan: BilanExtraction, cote: str, row_id: str, field: str) -> float | None:
    row = _get(bilan, cote, row_id)
    return getattr(row, field, None) if row else None


def _sum(bilan: BilanExtraction, cote: str, row_ids: list[str], field: str) -> float:
    total = 0.0
    for row_id in row_ids:
        value = _value(bilan, cote, row_id, field)
        if value is not None:
            total += value
    return round(total, 2)


def _close(a: float | None, b: float | None, tol: float = TOL) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def _control(
    cid: str,
    libelle: str,
    attendu: float | None,
    extrait: float | None,
    *,
    tol: float = TOL,
    details: str = "",
) -> dict:
    if attendu is None or extrait is None:
        statut = "NON_APPLICABLE"
        ecart = None
    else:
        ecart = round(extrait - attendu, 2)
        statut = "OK" if abs(ecart) <= tol else "ECHEC"
    return {
        "id": cid,
        "libelle": libelle,
        "statut": statut,
        "attendu": attendu,
        "extrait": extrait,
        "ecart": ecart,
        "details": details,
    }


def _section_leaves(bilan: BilanExtraction, cote: str, rubrique: str) -> list[str]:
    rows = bilan.actif if cote == "ACTIF" else bilan.passif
    return [r.id for r in rows if r.rubrique == rubrique and r.calculable and not r.memo]


def validate(bilan: BilanExtraction) -> dict:
    controls: list[dict] = []
    actif_fields = ["brut", "amortissements", "montant_net_n", "montant_net_n1"]
    passif_fields = ["montant_net_n", "montant_net_n1"]

    # 1) Actif : Brut - Amortissements = Net (exercice N)
    for row in bilan.actif:
        if row.brut is None and row.montant_net_n is None:
            continue
        brut = row.brut
        amort = row.amortissements or 0.0
        net = row.montant_net_n
        if brut is None or net is None:
            controls.append(
                _control(
                    f"ligne.{row.id}.brut_amort_net",
                    f"{row.poste} : Brut - Amortissements = Net",
                    None,
                    None,
                    details="Brut ou Net manquant",
                )
            )
            continue
        controls.append(
            _control(
                f"ligne.{row.id}.brut_amort_net",
                f"{row.poste} : Brut - Amortissements = Net",
                round(brut - amort, 2),
                net,
            )
        )

    # 2) Sous-totaux de rubrique : en-tete (ou total explicite) = somme des feuilles
    section_headers = {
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

    rows_all = bilan.actif + bilan.passif
    for (cote, rubrique), header_id in section_headers.items():
        fields = actif_fields if cote == "ACTIF" else passif_fields
        leaves = _section_leaves(bilan, cote, rubrique)
        leaf_rows = [r for r in rows_all if r.id in leaves]
        merged = any(r.fusionne for r in leaf_rows)

        if merged:
            # Cellule de montant fusionnee : le montant est porte par l'en-tete.
            # On verifie qu'il est present et qu'aucune ligne de detail ne le duplique.
            header = _get(bilan, cote, header_id)
            header_values = {
                field: getattr(header, field, None) for field in fields
            } if header else {}
            filled_details = {
                f"{r.poste}.{field}": getattr(r, field)
                for r in leaf_rows
                for field in fields
                if getattr(r, field) is not None
            }
            header_ok = any(value is not None for value in header_values.values())
            statut = "OK" if header_ok and not filled_details else "ECHEC"
            controls.append(
                {
                    "id": f"rubrique.{cote}.{rubrique}.fusion",
                    "libelle": f"{cote} rubrique {rubrique} : cellule fusionnee portee par l'en-tete",
                    "statut": statut,
                    "attendu": None,
                    "extrait": header_values,
                    "ecart": None,
                    "details": (
                        "montants dupliques sur des lignes de detail : " + str(filled_details)
                        if filled_details
                        else "detail non imprime (cellule fusionnee) : controle de somme ignore"
                    ),
                }
            )
            continue

        for field in fields:
            extracted = _value(bilan, cote, header_id, field)
            computed = _sum(bilan, cote, leaves, field)
            if extracted is None and computed == 0:
                continue
            controls.append(
                _control(
                    f"rubrique.{cote}.{rubrique}.{field}",
                    f"{cote} rubrique {rubrique} - {field} : total = somme des lignes",
                    computed,
                    extracted,
                    details=f"{len(leaves)} ligne(s) feuille(s)",
                )
            )

    # 3) Totaux explicites
    total_specs = [
        ("ACTIF", "actif.TOTAL_I", ["actif.A", "actif.B", "actif.C", "actif.D", "actif.E"]),
        ("ACTIF", "actif.TOTAL_II", ["actif.F", "actif.G", "actif.H", "actif.I"]),
        # La rubrique TRESO n'a pas de total imprime sur sa ligne d'en-tete
        # (contrairement a A/C/D/G) : le total est sur TOTAL III.  On somme
        # donc directement ses lignes feuilles.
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
    for cote, total_id, components in total_specs:
        fields = actif_fields if cote == "ACTIF" else passif_fields
        for field in fields:
            extracted = _value(bilan, cote, total_id, field)
            computed = _sum(bilan, cote, components, field)
            if extracted is None and computed == 0:
                continue
            controls.append(
                _control(
                    f"total.{cote}.{total_id.split('.')[-1]}.{field}",
                    f"{cote} {total_id.split('.')[-1]} - {field} : total = somme des composantes",
                    computed,
                    extracted,
                    details=" + ".join(c.split(".")[-1] for c in components),
                )
            )

    # 4) Equation fondamentale : actif = passif (total general)
    for field_actif, field_passif, label in [
        ("montant_net_n", "montant_net_n", "exercice N"),
        ("montant_net_n1", "montant_net_n1", "exercice N-1"),
    ]:
        actif_value = _value(bilan, "ACTIF", "actif.TOTAL_GENERAL", field_actif)
        passif_value = _value(bilan, "PASSIF", "passif.TOTAL_GENERAL", field_passif)
        controls.append(
            _control(
                f"equation.actif_passif.{label}",
                f"ACTIF = PASSIF (total general, {label})",
                actif_value,
                passif_value,
            )
        )

    # 5) Coherence des totaux de rubriques avec le total general (N)
    actif_tg = _value(bilan, "ACTIF", "actif.TOTAL_GENERAL", "montant_net_n")
    actif_sum = _sum(bilan, "ACTIF", ["actif.TOTAL_I", "actif.TOTAL_II", "actif.TOTAL_III"], "montant_net_n")
    controls.append(
        _control(
            "coherence.actif.tg",
            "ACTIF : TOTAL GENERAL = TOTAL I + TOTAL II + TOTAL III",
            actif_sum,
            actif_tg,
        )
    )

    counts = {"OK": 0, "ECHEC": 0, "NON_APPLICABLE": 0}
    for control in controls:
        counts[control["statut"]] += 1
    if counts["ECHEC"] == 0:
        statut_global = "OK"
    elif counts["ECHEC"] <= 3:
        statut_global = "AVERTISSEMENT"
    else:
        statut_global = "ECHEC"

    return {
        "fichier": bilan.document.fichier,
        "genere_le": datetime.now().isoformat(timespec="seconds"),
        "statut_global": statut_global,
        "tolerance_mad": TOL,
        "synthese": counts,
        "controles": controls,
    }


def print_summary(result: dict) -> None:
    print(f"Statut global : {result['statut_global']}  ({result['synthese']})")
    for control in result["controles"]:
        if control["statut"] == "ECHEC":
            print(
                f"  [ECHEC] {control['libelle']} | attendu={control['attendu']} "
                f"extrait={control['extrait']} ecart={control['ecart']} {control['details']}"
            )
    print(f"  {result['synthese']['OK']} controle(s) OK, {result['synthese']['ECHEC']} echec(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation comptable d'un bilan extrait")
    parser.add_argument("--input", type=Path, default=ROOT / "output" / "bilan_group_4.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    bilan = BilanExtraction.model_validate_json(args.input.read_text(encoding="utf-8"))
    result = validate(bilan)
    out = args.out or args.input.with_name(args.input.stem + ".validation.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(result)
    print(f"Rapport ecrit : {out}")


if __name__ == "__main__":
    main()
