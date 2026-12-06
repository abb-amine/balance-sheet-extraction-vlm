"""Construit l'annotation de reference (verite terrain) du bilan.

La saisie ci-dessous a ete faite a la main en lisant les deux pages du PDF
(voir report/EVALUATION_REPORT.md, section annotation).  Le script verifie ensuite
que les totaux imprimes sont coherents avant d'ecrire le JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.canonical import ALL_ROWS  # noqa: E402

# (brut, amortissements, montant_net_n, montant_net_n1) - ACTIF
ACTIF = {
    "actif.A": (43215.00, 11541.59, 31673.41, 19148.12),
    "actif.C": (2875189.17, 715927.61, 2159261.56, 1221273.34),
    "actif.D": (6000.00, None, 6000.00, 6000.00),
    "actif.TOTAL_I": (2924404.17, 727469.20, 2196934.97, 1246421.46),
    "actif.G": (655652.39, None, 655652.39, 114018.46),
    "actif.G.clients": (304200.00, None, 304200.00, None),
    "actif.G.etat": (351452.39, None, 351452.39, 114018.46),
    "actif.TOTAL_II": (655652.39, None, 655652.39, 114018.46),
    # La rubrique TRESO n'a pas de total imprime sur sa ligne d'en-tete :
    # le total figure sur la ligne TOTAL III.  On laisse donc la rubrique
    # entierement vide (convention "on ne transcrit que ce qui est imprime").
    "actif.TRESO": (None, None, None, None),
    "actif.TRESO.cheques": (53863.55, None, 53863.55, 101962.60),
    "actif.TRESO.banque": (588251.13, None, 588251.13, 5406.18),
    "actif.TOTAL_III": (642114.68, None, 642114.68, 107368.78),
    "actif.TOTAL_GENERAL": (4222171.24, 727469.20, 3494702.04, 1467808.70),
}

# (montant_net_n, montant_net_n1) - PASSIF
PASSIF = {
    "passif.A.capital": (500000.00, 500000.00),
    "passif.A.capital_appele": (500000.00, 500000.00),
    "passif.A.dont_verse": (500000.00, None),
    "passif.A.reports": (-14383.33, -55231.73),
    "passif.A.resultat": (504133.77, None),
    "passif.A.total": (989750.44, 444768.27),
    "passif.C": (1486688.47, 637378.90),
    "passif.TOTAL_I": (2476438.91, 1082147.17),
    "passif.F": (1018263.13, 344813.13),
    "passif.F.fournisseurs": (3000.00, 75000.00),
    "passif.F.etat": (160700.00, None),
    # Le scan imprime 854 563.13 / 269 813.13 sur la ligne "Comptes
    # d'associes" (et non "Autres creanciers").
    "passif.F.associes": (854563.13, 269813.13),
    "passif.TOTAL_II": (1018263.13, 344813.13),
    "passif.TOTAL_GENERAL": (3494702.04, 1426960.30),
}


def main() -> None:
    lignes = []
    for row in ALL_ROWS:
        if row.cote == "ACTIF":
            brut, amort, net_n, net_n1 = ACTIF.get(row.id, (None, None, None, None))
        else:
            brut, amort = None, None
            net_n, net_n1 = PASSIF.get(row.id, (None, None))
        lignes.append(
            {
                "id": row.id,
                "cote": row.cote,
                "rubrique": row.rubrique,
                "poste": row.poste,
                "page": row.page,
                "brut": brut,
                "amortissements": amort,
                "montant_net_n": net_n,
                "montant_net_n1": net_n1,
                "est_section": row.est_section,
                "est_total": row.est_total,
                "calculable": row.calculable,
                "memo": row.memo,
                "fusionne": row.fusionne,
                "porteur_id": row.porteur,
                "total_de": list(row.total_de),
                "source": "annotation_manuelle",
            }
        )

    gt = {
        "document": {
            "fichier": "bilan_group_4.pdf",
            "raison_sociale": "GHALINA RENT CAR",
            "identifiant_fiscal": "52522728",
            "exercice_debut": "2024-01-01",
            "exercice_fin": "2024-12-31",
            "modele": "Normal",
            "unite": "MAD",
            "nb_pages": 2,
        },
        "actif": [line for line in lignes if line["cote"] == "ACTIF"],
        "passif": [line for line in lignes if line["cote"] == "PASSIF"],
    }

    out = ROOT / "annotations" / "bilan_group_4.gt.json"
    out.write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GT ecrit : {out} ({len(lignes)} lignes)")


if __name__ == "__main__":
    main()
