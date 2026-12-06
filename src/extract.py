"""Extraction d'un bilan scanne avec un VLM.

Exemple :
    python -m src.extract --model qwen2.5vl:3b --host http://127.0.0.1:11500
    python -m src.extract --backend openai --model gpt-4o
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import jsonschema

from .canonical import ALL_ROWS, BLOCKS, ROW_BY_ID, CanonicalRow
from .prompts import (
    SYSTEM_PROMPT,
    build_block_prompt,
    build_idf_prompt,
    build_metadata_prompt,
)
from .schema import (
    BilanExtraction,
    DocumentMeta,
    LigneBilan,
    block_schema,
    idf_schema,
    metadata_schema,
    parse_amount,
)
from .vlm import VLMResponse, make_client

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = ROOT / "data" / "raw" / "bilan_group_4.pdf"
OUTPUT_DIR = ROOT / "output"


def normalize_label(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"\([a-z]\)", " ", text)  # (A), (B)...
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_json_object(text: str) -> dict:
    """Recupere le premier objet JSON, meme si le modele a ajoute du texte."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        raise ValueError("Aucun objet JSON dans la reponse")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : index + 1])
    raise ValueError("Objet JSON incomplet")


def _validate_or_raise(payload: dict, schema: dict) -> None:
    try:
        jsonschema.validate(payload, schema)
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path)
        raise ValueError(f"Schema invalide ({path}): {exc.message}") from exc


def call_structured(
    client,
    image_path: Path,
    system: str,
    user: str,
    schema: dict,
    max_retries: int = 1,
) -> tuple[dict, VLMResponse, list[dict]]:
    """Appel VLM + validation JSON Schema + une reprise en cas d'echec."""
    attempts: list[dict] = []
    prompt = user
    last_error = ""
    for attempt in range(max_retries + 1):
        response = client.chat(image_path, system, prompt, schema)
        record = {
            "attempt": attempt + 1,
            "latency_s": round(response.latency_s, 2),
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "content": response.content,
        }
        attempts.append(record)
        try:
            payload = extract_json_object(response.content)
            _validate_or_raise(payload, schema)
            record["valid"] = True
            return payload, response, attempts
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            record["valid"] = False
            record["error"] = last_error
            # On redonne la consigne + l'erreur, sans repeter l'image.
            prompt = (
                user
                + "\n\nTA REPONSE PRECEDENTE EST INVALIDE : "
                + last_error
                + "\nRecommence en respectant strictement le schema JSON et le nombre de lignes demande."
            )
    raise RuntimeError(f"Sortie VLM invalide apres {max_retries + 1} essais : {last_error}")


def align_predictions(
    payload: dict,
    rows: list[CanonicalRow],
) -> tuple[dict[str, dict], list[str]]:
    """Aligne les lignes predites sur la checklist canonique (id -> valeurs)."""
    warnings: list[str] = []
    by_norm = {normalize_label(r.poste): r for r in rows}
    assigned: dict[str, dict] = {}

    for pred in payload.get("lignes", []):
        label = str(pred.get("poste", ""))
        norm = normalize_label(label)
        row = by_norm.get(norm)
        if row is None:
            best = max(by_norm, key=lambda key: difflib.SequenceMatcher(None, norm, key).ratio(), default=None)
            score = difflib.SequenceMatcher(None, norm, best).ratio() if best else 0.0
            if best and score >= 0.80:
                row = by_norm[best]
                warnings.append(f"Libelle approche : '{label}' -> '{row.poste}' (score {score:.2f})")
            else:
                warnings.append(f"Libelle non reconnu, ignore : '{label}'")
                continue

        values = {
            "brut": parse_amount(pred.get("brut")),
            "amortissements": parse_amount(pred.get("amortissements")),
            "montant_net_n": parse_amount(pred.get("montant_net_n")),
            "montant_net_n1": parse_amount(pred.get("montant_net_n1")),
        }
        if row.id in assigned:
            warnings.append(f"Ligne dupliquee : '{row.poste}' (fusion des valeurs non nulles)")
            previous = assigned[row.id]
            for key, value in values.items():
                if previous.get(key) is None and value is not None:
                    previous[key] = value
        else:
            assigned[row.id] = values

    missing = [r.poste for r in rows if r.id not in assigned]
    if missing:
        warnings.append(f"{len(missing)} ligne(s) absente(s) de la sortie VLM : " + " | ".join(missing[:8]))
    return assigned, warnings


def extract_metadata(client, header_path: Path, idf_path: Path | None = None) -> tuple[DocumentMeta, dict]:
    schema = metadata_schema()
    payload, response, attempts = call_structured(
        client,
        header_path,
        SYSTEM_PROMPT,
        build_metadata_prompt(),
        schema,
        max_retries=1,
    )
    extra_attempts: list[dict] = []
    idf_source = "en-tete"
    if idf_path and idf_path.exists():
        # Lecture dediee de l'identifiant fiscal : demande dans le meme appel
        # que les autres metadonnees, les 8 chiffres sont souvent confondus
        # avec l'exercice ; isoles dans leur crop, ils sont lus sans erreur.
        try:
            idf_payload, idf_response, extra_attempts = call_structured(
                client,
                idf_path,
                SYSTEM_PROMPT,
                build_idf_prompt(),
                idf_schema(),
                max_retries=1,
            )
            digits = re.sub(r"\D", "", str(idf_payload.get("identifiant_fiscal") or ""))
            if len(digits) == 8:
                payload["identifiant_fiscal"] = digits
                idf_source = "crop dedie (8 chiffres)"
            attempts = attempts + extra_attempts
            response = idf_response
        except Exception:  # noqa: BLE001 - metadonnee secondaire
            pass

    meta = DocumentMeta(
        fichier="bilan_group_4.pdf",
        raison_sociale=payload.get("raison_sociale"),
        identifiant_fiscal=payload.get("identifiant_fiscal"),
        exercice_debut=payload.get("exercice_debut"),
        exercice_fin=payload.get("exercice_fin"),
        modele=payload.get("modele"),
        unite="MAD",
        nb_pages=2,
    )
    return meta, {
        "attempts": attempts,
        "latency_s": round(response.latency_s, 2),
        "payload": payload,
        "identifiant_fiscal_source": idf_source,
    }


def run(
    pdf: Path,
    model: str,
    backend: str,
    host: str | None,
    out_stem: str,
    block_names: list[str] | None = None,
    max_retries: int = 1,
    max_image_width: int = 1800,
) -> dict:
    started = time.perf_counter()
    client = make_client(backend, model, host, max_image_width=max_image_width)

    crops_dir = ROOT / "data" / "crops"
    header_path = crops_dir / "entete_p1.png"
    if not header_path.exists():
        raise SystemExit("Crops absents : lance d'abord `python -m src.preprocess`.")

    print(f"[1/4] Metadonnees ({client.backend}, {model}) ...")
    meta, meta_run = extract_metadata(client, header_path, crops_dir / "entete_idf.png")
    print(f"      {meta.raison_sociale} / IF {meta.identifiant_fiscal} / {meta.exercice_debut} -> {meta.exercice_fin}")

    selected = [b for b in BLOCKS if not block_names or b["name"] in block_names]
    block_runs: list[dict] = []
    assigned: dict[str, dict] = {}

    for index, block in enumerate(selected, start=1):
        cote = "ACTIF" if block["name"].startswith("actif") else "PASSIF"
        rows = block["rows"]
        schema = block_schema(rows, cote)  # type: ignore[arg-type]
        image_path = crops_dir / f"{block['name']}.png"
        print(f"[2/4] Bloc {index}/{len(selected)} : {block['name']} ({len(rows)} lignes) ...")
        prompt = build_block_prompt(block["name"], cote, rows, meta.model_dump())  # type: ignore[arg-type]
        try:
            payload, response, attempts = call_structured(
                client, image_path, SYSTEM_PROMPT, prompt, schema, max_retries=max_retries
            )
            block_values, warnings = align_predictions(payload, rows)
            assigned.update(block_values)
            block_runs.append(
                {
                    "name": block["name"],
                    "cote": cote,
                    "image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                    "nb_lignes_attendues": len(rows),
                    "nb_lignes_recues": len(payload.get("lignes", [])),
                    "latency_s": round(response.latency_s, 2),
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "warnings": warnings,
                    "attempts": attempts,
                }
            )
            print(f"      OK en {response.latency_s:.1f}s ({len(payload.get('lignes', []))} lignes)")
        except Exception as exc:  # noqa: BLE001 - on veut un rapport, pas un crash
            block_runs.append(
                {
                    "name": block["name"],
                    "cote": cote,
                    "image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
                    "nb_lignes_attendues": len(rows),
                    "error": str(exc),
                }
            )
            print(f"      ECHEC : {exc}")

    # Construction du bilan canonique complet (les blocs non demandes restent null).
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
            source=f"vlm:{backend}",
            confiance=0.9 if row.id in assigned else None,
        )
        (actif if row.cote == "ACTIF" else passif).append(ligne)

    bilan = BilanExtraction(document=meta, actif=actif, passif=passif)
    elapsed = time.perf_counter() - started

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_path = OUTPUT_DIR / f"{out_stem}.json"
    raw_path = OUTPUT_DIR / f"{out_stem}.raw.json"
    run_path = OUTPUT_DIR / f"{out_stem}.run.json"

    final_path.write_text(
        json.dumps(bilan.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    raw_run = {
        "backend": backend,
        "model": model,
        "host": host,
        "pdf": str(pdf),
        "elapsed_s": round(elapsed, 2),
        "metadata": meta_run,
        "blocks": block_runs,
        "lignes_remplies": sum(1 for line in actif + passif if any(
            v is not None for v in (line.brut, line.amortissements, line.montant_net_n, line.montant_net_n1)
        )),
        "lignes_total": len(actif) + len(passif),
    }
    raw_path.write_text(
        json.dumps({"bilan": bilan.model_dump(), "run": raw_run}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run_path.write_text(json.dumps(raw_run, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[3/4] JSON ecrit : {final_path}")
    print(f"[4/4] Termine en {elapsed:.1f}s")
    return raw_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction VLM d'un bilan marocain")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--backend", default="ollama", choices=["ollama", "openai", "openai-compatible"])
    parser.add_argument("--host", default=None, help="ex. http://127.0.0.1:11500")
    parser.add_argument("--out", default="bilan_group_4", help="nom de fichier sans extension")
    parser.add_argument("--blocks", nargs="*", default=None, help="sous-ensemble de blocs (debug)")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-image-width", type=int, default=1800)
    args = parser.parse_args()

    run(
        pdf=args.pdf,
        model=args.model,
        backend=args.backend,
        host=args.host,
        out_stem=args.out,
        block_names=args.blocks,
        max_retries=args.max_retries,
        max_image_width=args.max_image_width,
    )


if __name__ == "__main__":
    main()
