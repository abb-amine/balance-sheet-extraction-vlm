"""Decoupage en cellules (ligne x colonne) et detection des cellules vides.

Le VLM lit mal les colonnes : sur un bandeau de 4 colonnes, il confond
regulierement Brut / Net / Exercice precedent.  On lui donne donc **une
cellule a la fois**, contenant un seul nombre.

La geometrie du tableau est fixe pour ce scan (300 dpi) :

* ACTIF  : Brut | Amortissements | Net | Exercice precedent
* PASSIF : Exercice | Exercice precedent

La detection de cellule vide est faite par analyse de pixels (aucun chiffre
n'est lu par OpenCV) : une cellule sans encre n'est jamais envoyee au VLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .canonical import ACTIF_ROWS, PASSIF_ROWS, CanonicalRow
from .rows import TRESO_ACTIF_BANDS, compute_bands

#: Bornes horizontales des colonnes de montants, en fraction de la largeur.
#: Ces valeurs ne servent plus qu'a *localiser* les traits verticaux du
#: tableau : les bornes reelles sont mesurees sur chaque bande de ligne, car
#: le scan derive de ~10 px sur la hauteur (redressement imparfait).
COLUMNS_PAGE1: dict[str, tuple[float, float]] = {
    "brut": (0.435, 0.547),
    "amortissements": (0.552, 0.662),
    "montant_net_n": (0.667, 0.777),
    "montant_net_n1": (0.787, 0.982),
}
COLUMNS_PAGE2: dict[str, tuple[float, float]] = {
    "montant_net_n": (0.606, 0.754),
    "montant_net_n1": (0.762, 0.917),
}

#: Traits verticaux qui delimitent les colonnes de montants (ordonnes).
#: Page 1 : | brut | amortissements | net | net N-1 |
#: Page 2 : | exercice | exercice precedent | (le trait est double)
SEPARATORS_PAGE1: list[float] = [0.4331, 0.5496, 0.6645, 0.7812, 0.9244]
SEPARATORS_PAGE2: list[float] = [0.6036, 0.7575, 0.7615, 0.9196]

#: Indices des traits encadrant chaque colonne dans ``SEPARATORS_*``.
COLUMN_SPAN: dict[int, dict[str, tuple[int, int]]] = {
    1: {
        "brut": (0, 1),
        "amortissements": (1, 2),
        "montant_net_n": (2, 3),
        "montant_net_n1": (3, 4),
    },
    2: {
        "montant_net_n": (0, 1),
        "montant_net_n1": (2, 3),
    },
}

SEPARATORS = {1: SEPARATORS_PAGE1, 2: SEPARATORS_PAGE2}

#: Colonnes a lire pour chaque cote.
COLUMNS = {"ACTIF": COLUMNS_PAGE1, "PASSIF": COLUMNS_PAGE2}

#: Cas particuliers : le montant n'est pas dans les colonnes de droite.
SPECIAL_CELLS: dict[str, dict[str, tuple[float, float]]] = {
    # "dont verse" est imprime dans la colonne des libelles, souligne.
    "passif.A.dont_verse": {"montant_net_n": (0.300, 0.596)},
}

#: Hauteur de la bande autour du libelle pour les lignes normales.
BAND_HALF_HEIGHT = 24

#: Marge minimale (px) pour ne pas inclure les traits du tableau.
TRIM = 7


@dataclass(frozen=True)
class Cell:
    row_id: str
    cote: str
    field: str
    page: int
    x0: int
    y0: int
    x1: int
    y1: int
    empty: bool
    ink_pixels: int
    glyphes: int = 0


def count_glyphs(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> int:
    """Nombre de *glyphes* (chiffres) imprimes dans la cellule.

    Ce n'est pas de la lecture de chiffres : on compte des composantes
    connexes de taille de chiffre.  Le nombre obtenu doit egaler le nombre de
    chiffres de la transcription du VLM ; sinon la lecture a perdu ou ajoute
    un caractere (cas typique : un \"1\" de tete avale par le modele).
    """

    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return 0
    binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    )
    binary = cv2.subtract(binary, horizontal)
    height = crop.shape[0]
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8)
    glyphes = 0
    for index in range(1, count):
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 12:
            continue          # point decimal, virgule, poussiere
        if comp_h < 0.45 * height:
            continue          # fragment de trait ou tache
        if width < 3:
            continue          # trait vertical residuel
        glyphes += 1
    return glyphes


def _row_bands(page: int, gray: np.ndarray) -> dict[str, tuple[int, int]]:
    bands = compute_bands(page, gray)
    result: dict[str, tuple[int, int]] = {}
    for band in bands:
        if page == 1 and band.row.id in TRESO_ACTIF_BANDS:
            result[band.row.id] = (band.y0, band.y1)
        else:
            result[band.row.id] = (band.label_y - BAND_HALF_HEIGHT, band.label_y + BAND_HALF_HEIGHT)
    return result


def _ink_bbox(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int, int]:
    """Retourne la bbox de l'encre dans la cellule (hors traits).

    On supprime d'abord les longs traits, puis on ignore les composantes
    "trait vertical" (largeur <= 5 px, hauteur >= 12 px) : il s'agit de
    fragments de bordure de colonne qui, sinon, elargissent la bbox jusqu'au
    trait et font croire au VLM a un signe moins.
    """

    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return x0, y0, x1, y1, 0
    # Les traits de colonne sont a 1-2 px des bornes de la cellule : on blanchit
    # une bande de 4 px sur chaque bord pour ne pas les inclure dans la bbox
    # (sinon un fragment de trait est pris pour un signe moins).
    edge = 4
    if crop.shape[1] > 3 * edge:
        crop = crop.copy()
        crop[:, :edge] = 255
        crop[:, crop.shape[1] - edge :] = 255
    binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # Retire les longs traits horizontaux (bordures de lignes, soulignements).
    # On ne retire surtout pas les traits verticaux : un chiffre "1" est un
    # trait vertical de la hauteur de la bande.
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
    )
    cleaned = cv2.subtract(binary, horizontal)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    count = int((cleaned > 0).sum())
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
    components: list[tuple[int, int, int, int, int]] = []
    for label in range(1, n_labels):
        left, top, width, height, area = (int(v) for v in stats[label])
        if area < 5:
            continue
        components.append((left, top, left + width - 1, top + height - 1, area))
    if not components:
        return x0, y0, x1, y1, 0

    # Le montant est une suite de glyphes proches ; une tache ou un fragment
    # de bordure en est eloigne.  On garde le groupe de composantes le plus
    # "encre" (plus grande surface cumulee).
    components.sort(key=lambda c: c[0])
    clusters: list[list[tuple[int, int, int, int, int]]] = [[components[0]]]
    for component in components[1:]:
        right_edge = max(c[2] for c in clusters[-1])
        if component[0] - right_edge <= 25:
            clusters[-1].append(component)
        else:
            clusters.append([component])
    best = max(clusters, key=lambda cluster: sum(c[4] for c in cluster))

    pad = 5
    bx0 = max(0, min(c[0] for c in best) - pad)
    bx1 = min(crop.shape[1], max(c[2] for c in best) + 1 + pad)
    by0 = max(0, min(c[1] for c in best) - pad)
    by1 = min(crop.shape[0], max(c[3] for c in best) + 1 + pad)
    return x0 + bx0, y0 + by0, x0 + bx1, y0 + by1, count


def _detect_vertical(gray: np.ndarray, y0: int, y1: int, x_expected: int, half: int = 26) -> int | None:
    """Position exacte d'un trait vertical du tableau dans une bande de ligne.

    Le scan derive horizontalement avec l'ordonnee : on remesure donc le trait
    pour *chaque* ligne au lieu d'utiliser une fraction fixe de la largeur.
    """

    height, width = gray.shape
    y0 = max(0, y0)
    y1 = min(height, y1)
    if y1 - y0 < 10:
        return None
    x0 = max(0, x_expected - half)
    x1 = min(width, x_expected + half)
    band = gray[y0:y1, x0:x1]
    binary = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel_h = max(10, int(0.6 * (y1 - y0)))
    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_h))
    )
    column = (vertical > 0).sum(axis=0)
    if column.size == 0 or column.max() < 0.5 * (y1 - y0):
        return None
    peak = int(column.argmax())
    left = peak
    while left > 0 and column[left - 1] >= 0.5 * column[peak]:
        left -= 1
    right = peak
    while right < column.size - 1 and column[right + 1] >= 0.5 * column[peak]:
        right += 1
    return x0 + (left + right) // 2


def _column_edges(page: int, gray: np.ndarray, y0: int, y1: int) -> dict[str, tuple[int, int]]:
    """Bornes (x0, x1) de chaque colonne de montants pour une bande de ligne."""

    width = gray.shape[1]
    expected = [int(frac * width) for frac in SEPARATORS[page]]
    detected = [_detect_vertical(gray, y0, y1, x) for x in expected]
    # Comble les traits manquants et impose la monotonie (securite).
    xs: list[int] = []
    for position, fallback in zip(detected, expected):
        value = position if position is not None else fallback
        if xs and value <= xs[-1]:
            value = xs[-1] + 4
        xs.append(value)

    edges: dict[str, tuple[int, int]] = {}
    for field, (left_index, right_index) in COLUMN_SPAN[page].items():
        edges[field] = (xs[left_index] + 2, xs[right_index] - 2)
    return edges


def enumerate_cells(pages_dir: Path) -> list[Cell]:
    cells: list[Cell] = []
    for page, rows in ((1, ACTIF_ROWS), (2, PASSIF_ROWS)):
        gray = cv2.imread(str(pages_dir / f"bilan_group_4_p{page}.png"), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(pages_dir / f"bilan_group_4_p{page}.png")
        height, width = gray.shape
        bands = _row_bands(page, gray)
        for row in rows:
            if row.fusionne:
                continue
            y0, y1 = bands[row.id]
            fields = _column_edges(page, gray, y0, y1)
            fields.update(
                {
                    name: (int(fx0 * width), int(fx1 * width))
                    for name, (fx0, fx1) in SPECIAL_CELLS.get(row.id, {}).items()
                }
            )
            for field, (x0, x1) in fields.items():
                yy0 = max(0, y0) + TRIM
                yy1 = min(height - 1, y1) - TRIM
                bx0, by0, bx1, by1, ink = _ink_bbox(gray, x0, yy0, x1, yy1)
                cell_w = max(1, x1 - x0)
                box_w = bx1 - bx0
                box_h = by1 - by0
                # Une cellule hachuree (traits diagonaux) couvre presque toute
                # la largeur avec beaucoup d'encre : ce n'est pas un montant.
                hatched = ink > 1400 and (box_w / cell_w) > 0.85
                empty = ink < 60 or box_w < 30 or box_h < 14 or hatched
                glyphes = 0 if empty else count_glyphs(gray, bx0, by0, bx1, by1)
                cells.append(
                    Cell(
                        row_id=row.id,
                        cote=row.cote,
                        field=field,
                        page=page,
                        x0=bx0,
                        y0=by0,
                        x1=bx1,
                        y1=by1,
                        empty=empty,
                        ink_pixels=ink,
                        glyphes=glyphes,
                    )
                )
    return cells


def clean_crop(crop: np.ndarray) -> np.ndarray:
    """Retire les longs traits du tableau (bordures, soulignements).

    Les montants sont parfois imprimes sur une ligne soulignee, ou colles au
    trait vertical de la colonne.  Ces traits sont confondus par le VLM avec
    un signe moins.  On supprime donc :

    * les 2 colonnes de pixels des bords (fragments de traits verticaux) ;
    * les traits horizontaux plus longs que 70 % de la largeur de la cellule
      (un soulignement fait toute la largeur, un chiffre non).
    """

    if crop.size == 0:
        return crop
    height, width = crop.shape[:2]
    cleaned_gray = crop.copy()
    edge = 2
    if width > 3 * edge:
        cleaned_gray[:, :edge] = 255
        cleaned_gray[:, width - edge :] = 255

    binary = cv2.threshold(cleaned_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    horizontal_length = max(45, int(0.70 * width))
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_length, 1))
    )
    cleaned = cv2.subtract(binary, horizontal)
    return cv2.bitwise_not(cleaned)


def write_cell_crops(pages_dir: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = {
        page: cv2.imread(str(pages_dir / f"bilan_group_4_p{page}.png"), cv2.IMREAD_GRAYSCALE)
        for page in (1, 2)
    }
    manifest: list[dict] = []
    for cell in enumerate_cells(pages_dir):
        name = f"{cell.row_id}__{cell.field}.png"
        path = out_dir / name
        if not cell.empty:
            gray = pages[cell.page]
            crop = gray[cell.y0 : cell.y1, cell.x0 : cell.x1]
            crop = clean_crop(crop)
            crop = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
            cv2.imwrite(str(path), crop)
        manifest.append(
            {
                "row_id": cell.row_id,
                "cote": cell.cote,
                "field": cell.field,
                "page": cell.page,
                "box": [cell.x0, cell.y0, cell.x1, cell.y1],
                "empty": cell.empty,
                "ink_pixels": cell.ink_pixels,
                "glyphes": cell.glyphes,
                "image": None if cell.empty else name,
            }
        )
    return manifest


def main() -> None:
    import argparse
    import json

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Decoupe les cellules de montants")
    parser.add_argument("--pages", type=Path, default=root / "data" / "pages")
    parser.add_argument("--out", type=Path, default=root / "data" / "cells")
    args = parser.parse_args()

    manifest = write_cell_crops(args.pages, args.out)
    empty = sum(1 for m in manifest if m["empty"])
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(manifest)} cellules, dont {empty} vides -> {args.out}")


if __name__ == "__main__":
    main()
