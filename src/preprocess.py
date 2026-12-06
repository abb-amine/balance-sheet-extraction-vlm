"""Pretraitement du PDF scanne : rendu, redressement, amelioration, crops.

Usage :
    python -m src.preprocess --pdf data/raw/bilan_group_4.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from .canonical import BLOCKS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = ROOT / "data" / "raw" / "bilan_group_4.pdf"
PAGES_DIR = ROOT / "data" / "pages"
CROPS_DIR = ROOT / "data" / "crops"


def render_pdf(pdf_path: Path, dpi: int) -> list[np.ndarray]:
    doc = pymupdf.open(pdf_path)
    images: list[np.ndarray] = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        images.append(arr.copy())
    doc.close()
    return images


def estimate_skew(gray: np.ndarray, max_angle: float = 3.0, step: float = 0.2) -> float:
    """Estime l'inclinaison par profil de projection (variance des lignes)."""
    h, w = gray.shape
    scale = 1200.0 / max(w, 1)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-9, step):
        matrix = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), angle, 1.0)
        rotated = cv2.warpAffine(binary, matrix, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
        profile = rotated.sum(axis=1).astype(np.float64)
        score = float(np.var(np.diff(profile)))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.05:
        return gray
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def enhance(gray: np.ndarray) -> np.ndarray:
    """Denoise + contraste local, sans binarisation dure (le VLM prefere le gris)."""
    denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    # Un leger unsharp mask aide les petits caracteres des montants.
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
    sharp = cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def save_crop(image: np.ndarray, box: tuple[float, float, float, float], out: Path) -> dict:
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    px0, py0 = int(x0 * w), int(y0 * h)
    px1, py1 = int(x1 * w), int(y1 * h)
    crop = image[py0:py1, px0:px1]
    # Marge blanche : evite que le modele colle les montants au bord.
    crop = cv2.copyMakeBorder(crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), crop)
    return {
        "path": str(out.relative_to(ROOT)).replace("\\", "/"),
        "box_px": [px0, py0, px1, py1],
        "size_px": [int(crop.shape[1]), int(crop.shape[0])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretraitement du bilan scanne")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    pages = render_pdf(args.pdf, args.dpi)
    manifest: dict = {
        "pdf": str(args.pdf),
        "dpi": args.dpi,
        "pages": [],
        "crops": [],
        "traitements": [
            "rendu PyMuPDF en niveaux de gris",
            "estimation d'inclinaison par variance du profil de projection",
            "redressement bilineaire",
            "fastNlMeansDenoising",
            "CLAHE (clipLimit=2.0)",
            "unsharp mask",
            "crops par bloc avec marge blanche 16 px",
        ],
    }

    for index, page in enumerate(pages, start=1):
        skew = estimate_skew(page)
        deskewed = rotate(page, skew)
        enhanced = enhance(deskewed)
        page_path = PAGES_DIR / f"bilan_group_4_p{index}.png"
        cv2.imwrite(str(page_path), enhanced)
        manifest["pages"].append(
            {
                "page": index,
                "path": str(page_path.relative_to(ROOT)).replace("\\", "/"),
                "size_px": [int(enhanced.shape[1]), int(enhanced.shape[0])],
                "skew_deg": round(skew, 2),
            }
        )

        for block in BLOCKS:
            if block["page"] != index:
                continue
            crop_path = CROPS_DIR / f"{block['name']}.png"
            info = save_crop(enhanced, block["crop"], crop_path)
            info.update({"name": block["name"], "page": index, "box_frac": block["crop"]})
            manifest["crops"].append(info)

    # Crop d'en-tete pour les metadonnees (page 1).
    header_path = CROPS_DIR / "entete_p1.png"
    header_info = save_crop(
        enhance(rotate(pages[0], estimate_skew(pages[0]))),
        (0.020, 0.020, 0.985, 0.135),
        header_path,
    )
    header_info.update({"name": "entete_p1", "page": 1})
    manifest["crops"].append(header_info)

    # Zoom sur le bloc "Id. fiscal" en haut a droite (petits chiffres).
    idf_path = CROPS_DIR / "entete_idf.png"
    idf_info = save_crop(
        enhance(rotate(pages[0], estimate_skew(pages[0]))),
        (0.550, 0.000, 0.990, 0.045),
        idf_path,
    )
    idf_info.update({"name": "entete_idf", "page": 1})
    manifest["crops"].append(idf_info)

    manifest_path = ROOT / "data" / "preprocess_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
