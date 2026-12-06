"""Schemas Pydantic + JSON Schema envoye au VLM (sortie contrainte)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .canonical import CanonicalRow, Cote


class DocumentMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fichier: str
    raison_sociale: str | None = None
    identifiant_fiscal: str | None = None
    exercice_debut: str | None = None
    exercice_fin: str | None = None
    modele: str | None = None
    unite: str = "MAD"
    nb_pages: int = 0


class LigneBilan(BaseModel):
    """Une ligne du bilan.

    ``montant_net_n`` / ``montant_net_n1`` servent aux deux cotes :
    * ACTIF  : colonne ``Net`` de l'exercice N et de l'exercice N-1 ;
    * PASSIF : colonne ``Exercice`` et ``Exercice precedent``.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    cote: Literal["ACTIF", "PASSIF"]
    rubrique: str
    poste: str
    page: int
    brut: float | None = None
    amortissements: float | None = None
    montant_net_n: float | None = None
    montant_net_n1: float | None = None
    est_section: bool = False
    est_total: bool = False
    calculable: bool = False
    memo: bool = False
    fusionne: bool = False
    porteur_id: str | None = None
    total_de: list[str] = Field(default_factory=list)
    source: str = "vlm"
    confiance: float | None = None
    avertissements: list[str] = Field(default_factory=list)

    @field_validator("brut", "amortissements", "montant_net_n", "montant_net_n1", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            value = value.strip()
            if value in {"", "-", "--", "—", "–", "N/A", "n/a", "null", "None"}:
                return None
        return value

    @field_validator("brut", "amortissements", "montant_net_n", "montant_net_n1", mode="before")
    @classmethod
    def _clean_number(cls, value: Any) -> Any:
        return parse_amount(value)


class BilanExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    document: DocumentMeta
    actif: list[LigneBilan]
    passif: list[LigneBilan]


# ---------------------------------------------------------------------------
# Parsing des montants : le VLM peut renvoyer 1234.5, "1 234,50", "(1 234)"...
# ---------------------------------------------------------------------------

def parse_amount(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)

    text = str(value).strip()
    if not text:
        return None
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace(" ", "")
    text = text.replace("MAD", "").replace("DH", "").replace("Dhs", "").replace("dhs", "")
    text = text.replace("+", "")

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1]
    if text.startswith("-"):
        negative = True
        text = text[1:]

    # Le modele remplace parfois l'espace de milliers par une parenthese
    # ("500 (000.00)") : une parenthese *interne* n'est pas un signe.
    text = text.replace("(", "").replace(")", "")

    # 1 234,56 / 1.234,56 / 1234.56 / 1,234.56
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif text.count(".") > 1:
        # Plusieurs points : soit des separateurs de milliers fautifs
        # ("160.700.300"), soit un point decimal suivi d'un point parasite.
        groups = text.split(".")
        if groups[-1] and len(groups[-1]) == 2:
            text = "".join(groups[:-1]) + "." + groups[-1]
        else:
            text = "".join(groups)

    try:
        number = float(text)
    except ValueError:
        return None
    return round(-number if negative else number, 2)


# ---------------------------------------------------------------------------
# JSON Schema pour le decodage contraint (Ollama ``format`` / OpenAI
# ``json_schema``).  On force :
#   * une liste d'exactement N lignes (N = checklist du bloc) ;
#   * un ``poste`` choisi dans l'enum des libelles du bloc (pas d'invention) ;
#   * des valeurs number|null (les cases vides restent explicitement null).
# ---------------------------------------------------------------------------

_NUM_OR_NULL = {"anyOf": [{"type": "number"}, {"type": "null"}]}


def _ligne_schema(rows: list[CanonicalRow], cote: Cote) -> dict[str, Any]:
    props: dict[str, Any] = {
        "poste": {"type": "string", "enum": [r.poste for r in rows]},
    }
    if cote == "ACTIF":
        props.update(
            {
                "brut": _NUM_OR_NULL,
                "amortissements": _NUM_OR_NULL,
                "montant_net_n": _NUM_OR_NULL,
                "montant_net_n1": _NUM_OR_NULL,
            }
        )
        required = ["poste", "brut", "amortissements", "montant_net_n", "montant_net_n1"]
    else:
        props.update(
            {
                "montant_net_n": _NUM_OR_NULL,
                "montant_net_n1": _NUM_OR_NULL,
            }
        )
        required = ["poste", "montant_net_n", "montant_net_n1"]

    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def block_schema(rows: list[CanonicalRow], cote: Cote) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "lignes": {
                "type": "array",
                "minItems": len(rows),
                "maxItems": len(rows),
                "items": _ligne_schema(rows, cote),
            }
        },
        "required": ["lignes"],
        "additionalProperties": False,
    }


def cell_schema() -> dict[str, Any]:
    """Schema minimal pour la lecture d'une cellule unique.

    On demande une **chaine** (transcription OCR) et non un nombre : cela
    evite les arrondis du modele et permet de journaliser exactement ce qu'il
    a lu, puis de parser cote Python (``parse_amount``).
    """
    return {
        "type": "object",
        "properties": {"texte": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["texte"],
        "additionalProperties": False,
    }


def metadata_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "raison_sociale": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "identifiant_fiscal": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "exercice_debut": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "exercice_fin": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "modele": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["raison_sociale", "identifiant_fiscal", "exercice_debut", "exercice_fin", "modele"],
        "additionalProperties": False,
    }


def idf_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"identifiant_fiscal": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["identifiant_fiscal"],
        "additionalProperties": False,
    }


def schema_text(schema: dict[str, Any]) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2)
