"""Rendus multiples d'une cellule et vote de consensus.

Le VLM n'est pas *stable* sur un chiffre abime : selon le rendu (niveaux de
gris, binarisation d'Otsu, seuillage adaptatif, inversion), la lecture change.
Lire la meme cellule sous 3 rendus et garder la valeur majoritaire :

* corrige une partie des erreurs (la variante qui voit le glyphe complet est
  majoritaire) ;
* fournit surtout un **indicateur de fiabilite** (``accord / n_variantes``)
  que ``src.repair`` utilise pour savoir *quelle* cellule corriger quand une
  contrainte comptable est violee.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

#: Rendu par defaut : trois vues complementaires (pas quatre, pour eviter les
#: majorites 2-2).
DEFAULT_VARIANTS = ("gray", "otsu", "adaptive")

#: Largeur cible du crop envoye au modele.  384 px est la largeur qui a donne
#: les meilleurs resultats sur ce scan (600 px fait apparaitre des chiffres
#: parasites dans les zones abimees et provoque des erreurs d'un ordre de
#: grandeur).
TARGET_WIDTH = 384


def render(crop_path: Path, out_dir: Path, variant: str, width: int = TARGET_WIDTH) -> Path:
    """Ecrit le rendu ``variant`` du crop et retourne son chemin."""

    gray = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(crop_path)

    if variant == "gray":
        image = gray
        interpolation = cv2.INTER_LANCZOS4
    elif variant == "otsu":
        image = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        interpolation = cv2.INTER_NEAREST
    elif variant == "adaptive":
        image = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        interpolation = cv2.INTER_NEAREST
    elif variant == "invert":
        image = 255 - gray
        interpolation = cv2.INTER_LANCZOS4
    else:
        raise ValueError(f"Variante inconnue : {variant}")

    height = max(1, round(image.shape[0] * width / image.shape[1]))
    resized = cv2.resize(image, (width, height), interpolation=interpolation)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{crop_path.stem}__{variant}.png"
    cv2.imwrite(str(path), resized)
    return path


def render_all(
    crop_path: Path,
    out_dir: Path,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    width: int = TARGET_WIDTH,
) -> dict[str, Path]:
    return {variant: render(crop_path, out_dir, variant, width) for variant in variants}


def consensus(results: list[dict], priority: tuple[str, ...] = DEFAULT_VARIANTS) -> tuple[float | None, str | None, int]:
    """Vote majoritaire sur les valeurs lues.

    ``results`` : liste de ``{"variante": str, "texte": str|None, "valeur": float|None}``.
    Retourne ``(valeur, texte, accord)`` ; ``accord`` est le nombre de variantes
    qui ont produit cette valeur (0 si aucune lecture exploitable).
    """

    parsed = [item for item in results if item.get("valeur") is not None]
    if not parsed:
        return None, None, 0

    counts: dict[float, int] = {}
    for item in parsed:
        key = round(float(item["valeur"]), 2)
        counts[key] = counts.get(key, 0) + 1

    best_count = max(counts.values())
    tied = [value for value, count in counts.items() if count == best_count]
    if len(tied) == 1:
        chosen = tied[0]
    else:
        # Egalite : on suit l'ordre de priorite des rendus (gray d'abord).
        chosen = None
        for variant in priority:
            for item in parsed:
                if item["variante"] == variant and round(float(item["valeur"]), 2) in tied:
                    chosen = round(float(item["valeur"]), 2)
                    break
            if chosen is not None:
                break
        if chosen is None:
            chosen = tied[0]

    texte = next(
        (item["texte"] for item in parsed if round(float(item["valeur"]), 2) == chosen),
        None,
    )
    return chosen, texte, best_count
