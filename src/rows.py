"""Decoupage geometrique d'une ligne du bilan.

Le scan a une particularite facheuse : les montants ne sont pas toujours
alignes avec le libelle de leur ligne.

* dans la majorite des rubriques, le montant est imprime au meme niveau que
  le libelle (a +/- 20 px) ;
* dans la rubrique TRESORERIE de l'actif, les lignes sont courtes et les
  montants sont colles au bas de la cellule, c'est-a-dire au niveau du
  libelle de la ligne *suivante*.

Envoyer un bloc de plusieurs lignes au VLM 3B provoque donc un decalage
vertical d'une ligne.  La parade : on detecte la position de chaque libelle
par projection horizontale, puis on fabrique **une image par ligne** centree
sur le libelle (ou sur la bande de montants pour la tresorerie).

Le decoupage est purement geometrique : aucun montant n'est lu par OpenCV,
le VLM reste le seul lecteur des chiffres.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .canonical import ACTIF_ROWS, PASSIF_ROWS, CanonicalRow

#: Indices, dans la liste des "runs" de texte detectes sur la page, des
#: libelles de chaque ligne canonique.  Ces indices ont ete verifies
#: visuellement sur le scan (voir report/EVALUATION_REPORT.md).  Les runs
#: intermediaires sont des artefacts (traits, titres, notes de bas de page).
ROW_RUN_INDEX: dict[int, list[int]] = {
    # page 1 : 55 runs -> 49 lignes ACTIF
    1: list(range(2, 16)) + list(range(17, 22)) + list(range(23, 46)) + list(range(47, 54)),
    # page 2 : 47 runs -> 44 lignes PASSIF + note de bas de page.
    # Le libelle "CAPITAUX PROPRES" est imprime au meme niveau que l'entete
    # "PASSIF" : il partage donc le run 1 avec elle.
    2: [1] + list(range(2, 44)) + [45],
}

#: Lignes dont le montant est decale vers le bas (au niveau du libelle suivant).
#: On ne peut pas utiliser la bande centree sur le libelle : on fournit une
#: bande explicite (en fraction de la hauteur de page) qui encadre les chiffres.
TRESO_ACTIF_BANDS: dict[str, tuple[float, float]] = {
    "actif.TRESO": (0.808, 0.828),  # en-tete, pas de montant imprime
    "actif.TRESO.cheques": (0.840, 0.856),
    "actif.TRESO.banque": (0.858, 0.876),
    "actif.TRESO.caisses": (0.8735, 0.8800),  # ligne vide
    "actif.TOTAL_III": (0.880, 0.897),
}

#: Demi-hauteur de la bande autour du libelle pour les lignes "normales".
BAND_HALF_HEIGHT = 26


@dataclass(frozen=True)
class RowBand:
    row: CanonicalRow
    page: int
    y0: int
    y1: int
    label_y: int
    #: Pour la tresorerie, on ne garde que les colonnes de montants : cela
    #: evite que le libelle de la ligne suivante (imprime au meme niveau que
    #: le montant) ne soit visible dans l'image.
    amount_only: bool = False


def _page_rows(page: int) -> list[CanonicalRow]:
    return ACTIF_ROWS if page == 1 else PASSIF_ROWS


def detect_label_runs(gray: np.ndarray, x_left: float = 0.050, x_right: float = 0.400) -> list[dict]:
    """Detecte les lignes de texte de la colonne des libelles.

    Retourne une liste de dictionnaires ``{"y0", "y1", "center", "height"}``
    triee de haut en bas.  Les longs traits horizontaux et verticaux du
    tableau sont retires avant la projection pour ne pas fusionner les
    lignes de texte.
    """

    height, width = gray.shape
    x0, x1 = int(x_left * width), int(x_right * width)
    y0, y1 = int(0.03 * height), int(0.97 * height)
    roi = gray[y0:y1, x0:x1]

    binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))
    )
    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    )
    text = cv2.subtract(binary, cv2.bitwise_or(horizontal, vertical))

    projection = (text > 0).sum(axis=1).astype(float)
    smoothed = np.convolve(projection, np.ones(3) / 3, mode="same")
    threshold = max(3.0, smoothed.max() * 0.05)
    active = smoothed > threshold

    runs: list[dict] = []
    start: int | None = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= 6:
                runs.append(
                    {
                        "y0": start + y0,
                        "y1": index - 1 + y0,
                        "center": (start + index - 1) // 2 + y0,
                        "height": index - start,
                    }
                )
            start = None
    if start is not None and len(active) - start >= 6:
        runs.append(
            {
                "y0": start + y0,
                "y1": len(active) - 1 + y0,
                "center": (start + len(active) - 1) // 2 + y0,
                "height": len(active) - start,
            }
        )
    return runs


def compute_bands(page: int, gray: np.ndarray) -> list[RowBand]:
    """Associe chaque ligne canonique de la page a une bande verticale."""

    # La colonne des libelles du passif est plus large que celle de l'actif :
    # on inclut la zone ou s'ecrit "TOTAL GENERAL I+II+III".
    x_right = 0.595 if page == 2 else 0.400
    runs = detect_label_runs(gray, x_right=x_right)
    indices = ROW_RUN_INDEX[page]
    rows = _page_rows(page)
    if len(indices) != len(rows):
        raise ValueError(
            f"Page {page} : {len(indices)} indices de runs pour {len(rows)} lignes canoniques"
        )
    if len(runs) <= max(indices):
        raise ValueError(f"Page {page} : seulement {len(runs)} runs detectes")

    height = gray.shape[0]
    bands: list[RowBand] = []
    for row, run_index in zip(rows, indices):
        label = runs[run_index]
        amount_only = False
        if page == 1 and row.id in TRESO_ACTIF_BANDS:
            top, bottom = TRESO_ACTIF_BANDS[row.id]
            y0, y1 = int(top * height), int(bottom * height)
            amount_only = True
        else:
            y0 = max(0, label["center"] - BAND_HALF_HEIGHT)
            y1 = min(height - 1, label["center"] + BAND_HALF_HEIGHT)
        bands.append(
            RowBand(
                row=row,
                page=page,
                y0=y0,
                y1=y1,
                label_y=label["center"],
                amount_only=amount_only,
            )
        )
    return bands


def crop_row(gray: np.ndarray, band: RowBand, out_path: Path) -> dict:
    """Ecrit l'image d'une ligne et retourne ses metadonnees."""

    height, width = gray.shape
    margin = 12
    x0 = int(0.395 * width) if band.amount_only else 0
    crop = gray[band.y0 : band.y1, x0:width]
    crop = cv2.copyMakeBorder(crop, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)
    return {
        "id": band.row.id,
        "page": band.page,
        "label_y": band.label_y,
        "band": [band.y0, band.y1],
        "image": out_path.name,
        "size": [int(crop.shape[1]), int(crop.shape[0])],
    }


def build_row_crops(pages_dir: Path, out_dir: Path) -> list[dict]:
    """Genere une image par ligne canonique pour les deux pages."""

    manifest: list[dict] = []
    for page in (1, 2):
        page_path = pages_dir / f"bilan_group_4_p{page}.png"
        gray = cv2.imread(str(page_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(page_path)
        for band in compute_bands(page, gray):
            manifest.append(crop_row(gray, band, out_dir / f"{band.row.id}.png"))
    return manifest


def main() -> None:
    import argparse
    import json

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Decoupe une image par ligne du bilan")
    parser.add_argument("--pages", type=Path, default=root / "data" / "pages")
    parser.add_argument("--out", type=Path, default=root / "data" / "rows")
    args = parser.parse_args()

    manifest = build_row_crops(args.pages, args.out)
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(manifest)} lignes decoupees -> {args.out}")
    print(f"manifeste : {manifest_path}")


if __name__ == "__main__":
    main()
