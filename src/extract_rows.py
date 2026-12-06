"""Extraction VLM ligne par ligne.

Variante de ``src.extract`` adaptee aux scans ou les montants sont colles au
bas de la cellule.  On decoupe d'abord le tableau en bandeaux (un par ligne)
avec ``src.rows``, puis on demande au VLM de lire **une seule ligne** a la
fois.  Le modele n'a plus qu'a transcrire des chiffres : l'alignement
libelle <-> montant est resolu par la geometrie, pas par le VLM.

Exemple :
    python -m src.extract_rows --model qwen2.5vl:7b --host http://127.0.0.1:11500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .canonical import ALL_ROWS, CanonicalRow
from .extract import OUTPUT_DIR, ROOT, call_structured, extract_metadata
from .prompts import SYSTEM_PROMPT, build_row_prompt
from .rows import build_row_crops
from .schema import BilanExtraction, LigneBilan, block_schema, parse_amount
from .vlm import make_client


def _values_from_payload(payload: dict, row: CanonicalRow) -> dict:
    lignes = payload.get("lignes") or []
    if not lignes:
        raise ValueError("Reponse sans ligne")
    # Une seule ligne attendue ; on prend la premiere quelle que soit la
    # casse du libelle renvoye.
    pred = lignes[0]
    return {
        "brut": parse_amount(pred.get("brut")),
        "amortissements": parse_amount(pred.get("amortissements")),
        "montant_net_n": parse_amount(pred.get("montant_net_n")),
        "montant_net_n1": parse_amount(pred.get("montant_net_n1")),
    }


def run(
    model: str,
    backend: str,
    host: str | None,
    out_stem: str,
    max_retries: int = 1,
    max_image_width: int = 1800,
    only_ids: list[str] | None = None,
    rebuild_crops: bool = True,
) -> dict:
    started = time.perf_counter()
    client = make_client(backend, model, host, max_image_width=max_image_width)

    crops_dir = ROOT / "data" / "crops"
    rows_dir = ROOT / "data" / "rows"
    if rebuild_crops or not (rows_dir / "manifest.json").exists():
        print("[0/3] Decoupage geometrique des lignes ...")
        manifest = build_row_crops(ROOT / "data" / "pages", rows_dir)
        (rows_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"      {len(manifest)} bandeaux ecrits dans {rows_dir}")

    header_path = crops_dir / "entete_p1.png"
    if not header_path.exists():
        raise SystemExit("Crops absents : lance d'abord `python -m src.preprocess`.")

    print(f"[1/3] Metadonnees ({client.backend}, {model}) ...")
    meta, meta_run = extract_metadata(client, header_path, crops_dir / "entete_idf.png")
    print(f"      {meta.raison_sociale} / IF {meta.identifiant_fiscal} / {meta.exercice_debut} -> {meta.exercice_fin}")

    selected = [r for r in ALL_ROWS if not only_ids or r.id in only_ids]
    # Les lignes de detail dont la cellule de montant est fusionnee avec
    # l'en-tete ne sont pas interrogees : elles restent null (fidelite au
    # document, cf. canonical.py).
    queried = [r for r in selected if not r.fusionne]
    assigned: dict[str, dict] = {}
    row_runs: list[dict] = []

    for index, row in enumerate(queried, start=1):
        cote = row.cote
        schema = block_schema([row], cote)  # type: ignore[arg-type]
        image_path = rows_dir / f"{row.id}.png"
        prompt = build_row_prompt(row, cote, meta.model_dump())  # type: ignore[arg-type]
        try:
            payload, response, attempts = call_structured(
                client, image_path, SYSTEM_PROMPT, prompt, schema, max_retries=max_retries
            )
            values = _values_from_payload(payload, row)
            assigned[row.id] = values
            row_runs.append(
                {
                    "id": row.id,
                    "cote": cote,
                    "poste": row.poste,
                    "image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                    "latency_s": round(response.latency_s, 2),
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "values": values,
                    "attempts": attempts,
                }
            )
            shown = {k: v for k, v in values.items() if v is not None}
            print(f"[2/3] {index:02d}/{len(queried)} {row.id:28s} {shown}")
        except Exception as exc:  # noqa: BLE001 - on veut un rapport complet
            row_runs.append({"id": row.id, "cote": cote, "poste": row.poste, "error": str(exc)})
            print(f"[2/3] {index:02d}/{len(queried)} {row.id:28s} ECHEC : {exc}")

    actif: list[LigneBilan] = []
    passif: list[LigneBilan] = []
    for row in ALL_ROWS:
        values = assigned.get(row.id, {})
        ligne = LigneBilan(
            id=row.id,
            cote=row.cote,
            rubrique=row.rubrique,
            poste=row.poste,
            page=row.page,
            brut=values.get("brut"),
            amortissements=values.get("amortissements"),
            montant_net_n=values.get("montant_net_n"),
            montant_net_n1=values.get("montant_net_n1"),
            est_section=row.est_section,
            est_total=row.est_total,
            calculable=row.calculable,
            memo=row.memo,
            fusionne=row.fusionne,
            porteur_id=row.porteur,
            total_de=list(row.total_de),
            source=f"vlm:{backend}:{model}:row",
            confiance=0.95 if row.id in assigned else None,
        )
        (actif if row.cote == "ACTIF" else passif).append(ligne)

    bilan = BilanExtraction(document=meta, actif=actif, passif=passif)
    elapsed = time.perf_counter() - started

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_path = OUTPUT_DIR / f"{out_stem}.json"
    run_path = OUTPUT_DIR / f"{out_stem}.run.json"
    final_path.write_text(json.dumps(bilan.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    latencies = [r["latency_s"] for r in row_runs if "latency_s" in r]
    run_info = {
        "backend": backend,
        "model": model,
        "host": host,
        "mode": "row_by_row",
        "elapsed_s": round(elapsed, 2),
        "metadata": meta_run,
        "lignes_interrogees": len(queried),
        "lignes_fusionnees_ignorees": len(selected) - len(queried),
        "lignes_remplies": sum(
            1
            for line in actif + passif
            if any(v is not None for v in (line.brut, line.amortissements, line.montant_net_n, line.montant_net_n1))
        ),
        "latence_moyenne_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "latence_totale_vlm_s": round(sum(latencies), 2),
        "rows": row_runs,
    }
    run_path.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] JSON ecrit : {final_path} ({elapsed:.1f}s)")
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction VLM ligne par ligne")
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--backend", default="ollama", choices=["ollama", "openai-compatible"])
    parser.add_argument("--host", default=None)
    parser.add_argument("--out", default="bilan_group_4")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-image-width", type=int, default=1800)
    parser.add_argument("--ids", nargs="*", default=None, help="sous-ensemble de lignes (debug)")
    parser.add_argument("--no-rebuild-crops", action="store_true")
    args = parser.parse_args()

    run(
        model=args.model,
        backend=args.backend,
        host=args.host,
        out_stem=args.out,
        max_retries=args.max_retries,
        max_image_width=args.max_image_width,
        only_ids=args.ids,
        rebuild_crops=not args.no_rebuild_crops,
    )


if __name__ == "__main__":
    main()
