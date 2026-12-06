"""Evaluation de l'extraction vs une annotation de reference.

Metriques :
* exactitude des champs numeriques (sur les champs non nuls de la GT) ;
* precision / rappel / F1 au niveau des champs (les faux positifs = valeurs
  inventees dans une case vide sont penalises) ;
* exactitude "toutes cellules" (y compris les null correctement predits) ;
* exactitude stricte au niveau des lignes (toutes les valeurs d'une ligne) ;
* couverture, MAE, erreurs par colonne et par rubrique.

Usage :
    python -m src.evaluate --gt annotations/bilan_group_4.gt.json \
                           --pred output/bilan_group_4.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .schema import BilanExtraction, LigneBilan

ROOT = Path(__file__).resolve().parents[1]
FIELDS_ACTIF = ["brut", "amortissements", "montant_net_n", "montant_net_n1"]
FIELDS_PASSIF = ["montant_net_n", "montant_net_n1"]
TOL = 0.011


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(a, b, abs_tol=TOL, rel_tol=0)


def _index(bilan: BilanExtraction) -> dict[str, LigneBilan]:
    return {line.id: line for line in bilan.actif + bilan.passif}


def evaluate(gt: BilanExtraction, pred: BilanExtraction) -> dict:
    gt_rows = _index(gt)
    pred_rows = _index(pred)

    cells = Counter()
    errors: list[dict] = []
    per_field = defaultdict(Counter)
    per_rubrique = defaultdict(Counter)
    per_row_strict = Counter()

    for row_id, gt_row in gt_rows.items():
        pred_row = pred_rows.get(row_id)
        fields = FIELDS_ACTIF if gt_row.cote == "ACTIF" else FIELDS_PASSIF
        row_gt_cells = 0
        row_correct = 0
        row_extra = 0
        row_missing = 0
        row_wrong = 0

        for field in fields:
            gt_value = getattr(gt_row, field)
            pred_value = getattr(pred_row, field) if pred_row else None
            key = (gt_row.cote, field)

            if gt_value is None:
                if pred_value is None:
                    cells["null_correct"] += 1
                else:
                    cells["extra"] += 1
                    row_extra += 1
                    per_field[key]["extra"] += 1
                    per_rubrique[(gt_row.cote, gt_row.rubrique)]["extra"] += 1
                    errors.append(
                        {
                            "type": "valeur_inventee",
                            "id": row_id,
                            "poste": gt_row.poste,
                            "champ": field,
                            "gt": None,
                            "pred": pred_value,
                        }
                    )
                continue

            row_gt_cells += 1
            cells["gt"] += 1
            per_field[key]["gt"] += 1
            per_rubrique[(gt_row.cote, gt_row.rubrique)]["gt"] += 1

            if pred_value is None:
                cells["missing"] += 1
                row_missing += 1
                per_field[key]["missing"] += 1
                per_rubrique[(gt_row.cote, gt_row.rubrique)]["missing"] += 1
                errors.append(
                    {
                        "type": "manquant",
                        "id": row_id,
                        "poste": gt_row.poste,
                        "champ": field,
                        "gt": gt_value,
                        "pred": None,
                    }
                )
            elif _close(gt_value, pred_value):
                cells["tp"] += 1
                row_correct += 1
                per_field[key]["tp"] += 1
                per_rubrique[(gt_row.cote, gt_row.rubrique)]["tp"] += 1
            else:
                cells["wrong"] += 1
                row_wrong += 1
                per_field[key]["wrong"] += 1
                per_rubrique[(gt_row.cote, gt_row.rubrique)]["wrong"] += 1
                errors.append(
                    {
                        "type": "erreur",
                        "id": row_id,
                        "poste": gt_row.poste,
                        "champ": field,
                        "gt": gt_value,
                        "pred": pred_value,
                        "ecart": round(pred_value - gt_value, 2),
                    }
                )

        if row_gt_cells == 0 and row_extra == 0:
            per_row_strict["empty_correct"] += 1
        elif row_gt_cells > 0 and row_correct == row_gt_cells and row_extra == 0:
            per_row_strict["strict_ok"] += 1
        else:
            per_row_strict["strict_ko"] += 1

        # Couverture : toutes les valeurs GT de la ligne sont-elles presentes ?
        if row_gt_cells > 0:
            if row_missing == 0:
                per_row_strict["covered"] += 1
            if row_correct == row_gt_cells and row_extra == 0:
                per_row_strict["complete_and_exact"] += 1

    tp = cells["tp"]
    wrong = cells["wrong"]
    missing = cells["missing"]
    extra = cells["extra"]
    total_gt = cells["gt"]
    total_cells = total_gt + cells["null_correct"] + extra

    precision = tp / (tp + wrong + extra) if (tp + wrong + extra) else 0.0
    recall = tp / total_gt if total_gt else 0.0
    f1 = 2 * tp / (2 * tp + wrong + missing + extra) if (2 * tp + wrong + missing + extra) else 0.0
    mae = (
        sum(abs(item["ecart"]) for item in errors if item["type"] == "erreur") / wrong
        if wrong
        else 0.0
    )

    per_field_out = {}
    for (cote, field), counts in sorted(per_field.items()):
        n = counts["gt"]
        per_field_out[f"{cote}.{field}"] = {
            "gt_non_nuls": n,
            "corrects": counts["tp"],
            "erreurs": counts["wrong"],
            "manquants": counts["missing"],
            "inventes": counts["extra"],
            "exactitude": round(counts["tp"] / n, 4) if n else None,
        }

    per_rubrique_out = {}
    for (cote, rubrique), counts in sorted(per_rubrique.items()):
        n = counts["gt"]
        per_rubrique_out[f"{cote}.{rubrique}"] = {
            "gt_non_nuls": n,
            "corrects": counts["tp"],
            "erreurs": counts["wrong"],
            "manquants": counts["missing"],
            "inventes": counts["extra"],
            "exactitude": round(counts["tp"] / n, 4) if n else None,
        }

    return {
        "fichiers": {"gt": gt.document.fichier, "prediction": pred.document.fichier},
        "cellules": {
            "champs_gt_non_nuls": total_gt,
            "corrects": tp,
            "erreurs": wrong,
            "manquants": missing,
            "inventes": extra,
            "nulls_corrects": cells["null_correct"],
            "toutes_cellules": total_cells,
            "exactitude_champs": round(tp / total_gt, 4) if total_gt else 0.0,
            "precision": round(precision, 4),
            "rappel": round(recall, 4),
            "f1": round(f1, 4),
            "exactitude_toutes_cellules": round((tp + cells["null_correct"]) / total_cells, 4) if total_cells else 0.0,
            "mae_mad": round(mae, 2),
        },
        "lignes": {
            "lignes_gt_non_vides": sum(1 for r in gt_rows.values() if any(
                getattr(r, f) is not None
                for f in (FIELDS_ACTIF if r.cote == "ACTIF" else FIELDS_PASSIF)
            )),
            "lignes_strictement_exactes": per_row_strict["strict_ok"],
            "lignes_avec_erreur": per_row_strict["strict_ko"],
            "lignes_vides_correctes": per_row_strict["empty_correct"],
            "lignes_couvertes": per_row_strict["covered"],
            "exactitude_lignes_stricte": round(
                per_row_strict["strict_ok"] / max(per_row_strict["strict_ok"] + per_row_strict["strict_ko"], 1), 4
            ),
        },
        "par_colonne": per_field_out,
        "par_rubrique": per_rubrique_out,
        "erreurs": errors,
    }


def print_summary(result: dict) -> None:
    cells = result["cellules"]
    rows = result["lignes"]
    print(
        f"Champs GT non nuls : {cells['champs_gt_non_nuls']} | corrects={cells['corrects']} "
        f"erreurs={cells['erreurs']} manquants={cells['manquants']} inventes={cells['inventes']}"
    )
    print(
        f"Exactitude champs = {cells['exactitude_champs']:.1%} | precision={cells['precision']:.1%} "
        f"rappel={cells['rappel']:.1%} F1={cells['f1']:.1%} | toutes cellules={cells['exactitude_toutes_cellules']:.1%}"
    )
    print(
        f"Lignes strictement exactes = {rows['lignes_strictement_exactes']}/{rows['lignes_gt_non_vides']} "
        f"({rows['exactitude_lignes_stricte']:.1%}) | couvertes={rows['lignes_couvertes']}"
    )
    print(f"MAE = {cells['mae_mad']:.2f} MAD")
    print("Par colonne :")
    for key, value in result["par_colonne"].items():
        print(f"  {key:35s} {value['corrects']:3d}/{value['gt_non_nuls']:3d} = {value['exactitude'] or 0:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation de l'extraction VLM")
    parser.add_argument("--gt", type=Path, default=ROOT / "annotations" / "bilan_group_4.gt.json")
    parser.add_argument("--pred", type=Path, default=ROOT / "output" / "bilan_group_4.json")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "bilan_group_4.metrics.json")
    args = parser.parse_args()

    gt = BilanExtraction.model_validate_json(args.gt.read_text(encoding="utf-8"))
    pred = BilanExtraction.model_validate_json(args.pred.read_text(encoding="utf-8"))
    result = evaluate(gt, pred)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(result)
    print(f"Metriques ecrites : {args.out}")


if __name__ == "__main__":
    main()
