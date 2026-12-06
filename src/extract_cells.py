"""Extraction VLM cellule par cellule (ligne x colonne).

C'est la troisieme et derniere variante du pipeline, apres :

1. ``src.extract``      : un bloc de plusieurs lignes par appel -> decalage
   vertical d'une ligne et confusion de colonnes ;
2. ``src.extract_rows`` : une ligne (4 colonnes) par appel -> meilleur, mais
   le modele confond encore Brut / Net / N-1 ;
3. ``src.extract_cells``: **une cellule (un seul nombre) par appel**.

La geometrie du tableau est connue (``src.cells``) et les cellules vides sont
detectees par analyse de pixels : elles ne sont jamais envoyees au VLM.  La
tache du modele se reduit a de l'OCR de chiffres, ce qui est beaucoup plus
robuste sur un scan.

Exemple :
    python -m src.extract_cells --model qwen2.5vl:7b --host http://127.0.0.1:11500
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .canonical import ALL_ROWS, ROW_BY_ID
from .cells import write_cell_crops
from .extract import OUTPUT_DIR, ROOT, call_structured, extract_metadata
from .prompts import SYSTEM_PROMPT, build_cell_prompt
from .schema import BilanExtraction, LigneBilan, cell_schema, parse_amount
from .variants import DEFAULT_VARIANTS, consensus, render_all
from .vlm import make_client

CELLS_DIR = ROOT / "data" / "cells"
VARIANTS_DIR = CELLS_DIR / "variants"


def load_manifest(rebuild: bool) -> list[dict]:
    manifest_path = CELLS_DIR / "manifest.json"
    if rebuild or not manifest_path.exists():
        print("[0/3] Decoupage geometrique des cellules ...")
        manifest = write_cell_crops(ROOT / "data" / "pages", CELLS_DIR)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        empty = sum(1 for item in manifest if item["empty"])
        print(f"      {len(manifest)} cellules, dont {empty} vides")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def select_cell(
    record: dict, results: list[dict], variants: tuple[str, ...]
) -> tuple[float | None, str | None, int, int, bool]:
    """Choisit la valeur retenue d'une cellule a partir des lectures variantes.

    Selection par **vote majoritaire** : sur ce scan, les trois rendus ne font
    pas les memes erreurs (une binarisation lit correctement un chiffre que le
    niveau de gris deforme, et inversement).  Le consensus corrige donc des
    lectures isolees ; en cas d'egalite, la priorite va au rendu gris.

    Retourne ``(valeur, texte, accord, n_lues, coherent_glyphes)``.
    """

    value, texte, accord = consensus(results, variants)
    n_readable = sum(1 for item in results if item.get("valeur") is not None)
    digits = len(re.sub(r"\D", "", texte or ""))
    coherent = abs(digits - record.get("glyphes", 0)) <= 1
    return value, texte, accord, n_readable, coherent


def run(
    model: str,
    backend: str,
    host: str | None,
    out_stem: str,
    max_retries: int = 1,
    max_image_width: int = 1800,
    min_image_width: int | None = 384,
    only_rows: list[str] | None = None,
    limit: int | None = None,
    rebuild_cells: bool = True,
    dry_run: bool = False,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    resume: Path | None = None,
) -> dict:
    started = time.perf_counter()
    client = make_client(
        backend,
        model,
        host,
        max_image_width=max_image_width,
        min_image_width=min_image_width,
    )

    manifest = load_manifest(rebuild_cells)
    non_empty = [item for item in manifest if not item["empty"]]
    if only_rows:
        non_empty = [item for item in non_empty if item["row_id"] in only_rows]
    if limit:
        non_empty = non_empty[:limit]
    print(f"[1/3] {len(non_empty)} cellules non vides a lire ({client.backend}, {model})")

    if dry_run:
        for item in non_empty:
            print(f"      {item['row_id']:30s} {item['field']:20s} {item['image']}")
        return {"mode": "dry_run", "cellules": len(non_empty)}

    header_path = ROOT / "data" / "crops" / "entete_p1.png"
    if not header_path.exists():
        raise SystemExit("Crops absents : lance d'abord `python -m src.preprocess`.")

    print("[1/3] Metadonnees ...")
    meta, meta_run = extract_metadata(client, header_path, ROOT / "data" / "crops" / "entete_idf.png")
    print(
        f"      {meta.raison_sociale} / IF {meta.identifiant_fiscal} / "
        f"{meta.exercice_debut} -> {meta.exercice_fin}"
    )

    schema = cell_schema()
    values: dict[str, dict[str, float | None]] = {}
    cell_runs: list[dict] = []

    # Reprise apres incident : on reutilise les cellules deja lues avec succes.
    previous: dict[tuple[str, str], dict] = {}
    if resume and resume.exists():
        payload = json.loads(resume.read_text(encoding="utf-8"))
        for record in payload.get("cells", []):
            if record.get("valeur") is not None:
                previous[(record["row_id"], record["field"])] = record
        print(f"      reprise : {len(previous)} cellule(s) deja lues")

    for index, item in enumerate(non_empty, start=1):
        row = ROW_BY_ID[item["row_id"]]
        field = item["field"]
        image_path = CELLS_DIR / item["image"]
        prompt = build_cell_prompt(row, row.cote, field, meta.model_dump())
        stored = previous.get((row.id, field))
        if stored is not None:
            # Reprise : on reutilise les lectures brutes des variantes et on
            # re-applique le selecteur courant (il peut avoir change depuis).
            stored = dict(stored)
            results = stored.get("variantes") or []
            value, texte, accord, n_parseables, coherent = select_cell(
                stored, results, variants
            )
            stored.update(
                {
                    "texte": texte,
                    "valeur": value,
                    "selection": "consensus",
                    "accord": accord,
                    "n_variantes_lues": n_parseables,
                    "coherent_glyphes": coherent,
                }
            )
            cell_runs.append(stored)
            if value is not None:
                values.setdefault(row.id, {})[field] = value
            print(
                f"[2/3] {index:02d}/{len(non_empty)} {row.id:30s} {field:20s} "
                f"{'-' if value is None else f'{value:,.2f}'} ({accord}/{n_parseables}) (repris)"
            )
            continue
        record: dict = {
            "row_id": row.id,
            "cote": row.cote,
            "poste": row.poste,
            "field": field,
            "page": item["page"],
            "image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
            "box": item["box"],
            "glyphes": item.get("glyphes", 0),
        }
        results: list[dict] = []
        for variant, variant_path in render_all(image_path, VARIANTS_DIR, variants).items():
            try:
                payload, response, attempts = call_structured(
                    client, variant_path, SYSTEM_PROMPT, prompt, schema, max_retries=max_retries
                )
                texte = payload.get("texte")
                results.append(
                    {
                        "variante": variant,
                        "texte": texte,
                        "valeur": parse_amount(texte),
                        "latency_s": round(response.latency_s, 2),
                        "attempts": attempts,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - on veut un rapport complet
                results.append(
                    {"variante": variant, "texte": None, "valeur": None, "error": str(exc)}
                )

        value, texte, accord, n_parseables, coherent = select_cell(record, results, variants)
        record.update(
            {
                "texte": texte,
                "valeur": value,
                "selection": "consensus",
                "accord": accord,
                "n_variantes": len(results),
                "n_variantes_lues": n_parseables,
                "chiffres_transcrits": len(re.sub(r"\D", "", texte or "")),
                "coherent_glyphes": coherent,
                "latency_s": round(sum(r.get("latency_s", 0.0) for r in results), 2),
                "variantes": results,
            }
        )
        if value is not None:
            values.setdefault(row.id, {})[field] = value
        flag = "" if coherent else "  [glyphes]"
        print(
            f"[2/3] {index:02d}/{len(non_empty)} {row.id:30s} {field:20s} "
            f"{'-' if value is None else f'{value:,.2f}'} ({accord}/{n_parseables}){flag}"
        )
        cell_runs.append(record)

    actif: list[LigneBilan] = []
    passif: list[LigneBilan] = []
    for row in ALL_ROWS:
        row_values = values.get(row.id, {})
        ligne = LigneBilan(
            id=row.id,
            cote=row.cote,
            rubrique=row.rubrique,
            poste=row.poste,
            page=row.page,
            brut=row_values.get("brut"),
            amortissements=row_values.get("amortissements"),
            montant_net_n=row_values.get("montant_net_n"),
            montant_net_n1=row_values.get("montant_net_n1"),
            est_section=row.est_section,
            est_total=row.est_total,
            calculable=row.calculable,
            memo=row.memo,
            fusionne=row.fusionne,
            porteur_id=row.porteur,
            total_de=list(row.total_de),
            source=f"vlm:{backend}:{model}:cell",
            confiance=0.97 if row.id in values else None,
        )
        (actif if row.cote == "ACTIF" else passif).append(ligne)

    bilan = BilanExtraction(document=meta, actif=actif, passif=passif)
    elapsed = time.perf_counter() - started

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # La sortie de l'extraction VLM est la version *brute* : la version livrable
    # (reparée) est produite ensuite par ``src.repair``.
    final_path = OUTPUT_DIR / f"{out_stem}.raw.json"
    run_path = OUTPUT_DIR / f"{out_stem}.run.json"
    final_path.write_text(json.dumps(bilan.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    latencies = [r["latency_s"] for r in cell_runs if "latency_s" in r]
    errors = [r for r in cell_runs if r.get("valeur") is None]

    # Controle de COMPLETUDE, independant des montants : la geometrie sait
    # a l'avance quelles cellules contiennent un nombre (les autres sont vides
    # sur le scan).  Toute cellule attendue mais non lue est signalee.
    attendues = len(non_empty)
    lues = sum(1 for r in cell_runs if r.get("valeur") is not None)
    manquantes = [f"{r['row_id']}.{r['field']}" for r in cell_runs if r.get("valeur") is None]
    completude = round(lues / attendues, 4) if attendues else 1.0
    if manquantes:
        print(f"[3/3] ATTENTION : {len(manquantes)} cellule(s) non lue(s) : {manquantes}")

    run_info = {
        "backend": backend,
        "model": model,
        "host": host,
        "mode": "cell_by_cell+multi_variantes",
        "variantes": list(variants),
        "elapsed_s": round(elapsed, 2),
        "metadata": meta_run,
        "cellules_non_vides": len(non_empty),
        "cellules_lues": len(cell_runs),
        "cellules_attendues": attendues,
        "cellules_valeur_non_nulle": lues,
        "cellules_manquantes": manquantes,
        "completude": completude,
        "cellules_null_ou_erreur": len(errors),
        "cellules_unanimes": sum(
            1 for r in cell_runs if r.get("n_variantes_lues") and r.get("accord") == r.get("n_variantes_lues")
        ),
        "cellules_instables": sum(
            1 for r in cell_runs if (r.get("accord") or 0) < (r.get("n_variantes_lues") or 0)
        ),
        "cellules_glyphes_incoherents": sum(1 for r in cell_runs if not r.get("coherent_glyphes")),
        "latence_moyenne_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "latence_totale_vlm_s": round(sum(latencies), 2),
        "appels_vlm": len(cell_runs) * len(variants),
        "cells": cell_runs,
    }
    run_path.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] JSON ecrit : {final_path} ({elapsed:.1f}s)")
    print(f"      journal : {run_path}")
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction VLM cellule par cellule")
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--backend", default="ollama", choices=["ollama", "openai-compatible"])
    parser.add_argument("--host", default=None)
    parser.add_argument("--out", default="bilan_group_4")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-image-width", type=int, default=1800)
    parser.add_argument("--min-image-width", type=int, default=384)
    parser.add_argument("--rows", nargs="*", default=None, help="sous-ensemble de lignes (debug)")
    parser.add_argument("--limit", type=int, default=None, help="limiter le nombre de cellules")
    parser.add_argument("--no-rebuild-cells", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="lister les cellules sans appeler le VLM")
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help=f"rendus a voter, separes par des virgules ({', '.join(DEFAULT_VARIANTS)})",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="journal .run.json d'une execution precedente : reutilise les cellules deja lues",
    )
    args = parser.parse_args()

    run(
        model=args.model,
        backend=args.backend,
        host=args.host,
        out_stem=args.out,
        max_retries=args.max_retries,
        max_image_width=args.max_image_width,
        min_image_width=args.min_image_width,
        only_rows=args.rows,
        limit=args.limit,
        rebuild_cells=not args.no_rebuild_cells,
        dry_run=args.dry_run,
        variants=tuple(v.strip() for v in args.variants.split(",") if v.strip()),
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
