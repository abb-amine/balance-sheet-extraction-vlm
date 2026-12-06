"""Modele canonique du bilan marocain (CGNC, modele normal).

Le document traite est un bilan ``Modele Normal`` presente sur deux pages :
page 1 = ACTIF, page 2 = PASSIF.  Les libelles CGNC sont connus : on s'en sert
comme "checklist" dans le prompt et comme referentiel pour aligner la sortie
du VLM.  Cela evite deux erreurs classiques :

* le VLM oublie des lignes vides (postes non servis de l'exercice) ;
* le VLM invente des lignes ou decale les colonnes.

Chaque ligne canonique porte un identifiant stable (``id``) et des attributs
qui disent comment la valider :
``est_section``   : en-tete de rubrique (A, B, C, ...)
``est_total``     : ligne qui porte un sous-total (en-tete de rubrique servi
                    ou ligne TOTAL explicite)
``calculable``    : ligne feuille qui entre dans la somme de sa rubrique
``memo``          : ligne de memo (Capital appele / dont verse), exclue des
                    sommes pour ne pas double-compter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Cote = Literal["ACTIF", "PASSIF"]


@dataclass(frozen=True)
class CanonicalRow:
    id: str
    cote: Cote
    rubrique: str
    poste: str
    page: int
    est_section: bool = False
    est_total: bool = False
    calculable: bool = False
    memo: bool = False
    #: Cellule de montant fusionnee verticalement sur plusieurs lignes de
    #: detail : le montant est imprime une seule fois, sur la ligne d'en-tete
    #: de rubrique (``porteur``).  Les lignes de detail valent alors null.
    fusionne: bool = False
    porteur: str | None = None
    #: Sous-total explicitement imprime dont la valeur est la somme des
    #: rubriques listees (ex. TOTAL I = A+B+C+D+E).
    total_de: tuple[str, ...] = field(default_factory=tuple)


def _r(
    rid: str,
    cote: Cote,
    rubrique: str,
    poste: str,
    page: int,
    *,
    section: bool = False,
    total: bool = False,
    calc: bool = False,
    memo: bool = False,
    fusionne: bool = False,
    porteur: str | None = None,
    total_de: tuple[str, ...] = (),
) -> CanonicalRow:
    return CanonicalRow(
        id=rid,
        cote=cote,
        rubrique=rubrique,
        poste=poste,
        page=page,
        est_section=section,
        est_total=total,
        calculable=calc,
        memo=memo,
        fusionne=fusionne,
        porteur=porteur,
        total_de=total_de,
    )


ACTIF_ROWS: list[CanonicalRow] = [
    # A - Immobilisations en non valeurs
    _r("actif.A", "ACTIF", "A", "IMMOBILISATIONS EN NON VALEURS (A)", 1, section=True, total=True),
    _r("actif.A.frais", "ACTIF", "A", "Frais preliminaires", 1, calc=True, fusionne=True, porteur="actif.A"),
    _r("actif.A.charges", "ACTIF", "A", "Charges a repartir sur plusieurs exercices", 1, calc=True, fusionne=True, porteur="actif.A"),
    _r("actif.A.primes", "ACTIF", "A", "Primes de remboursement des obligations", 1, calc=True, fusionne=True, porteur="actif.A"),
    # B - Immobilisations incorporelles
    _r("actif.B", "ACTIF", "B", "IMMOBILISATIONS INCORPORELLES (B)", 1, section=True, total=True),
    _r("actif.B.rd", "ACTIF", "B", "Immobilisations en recherche et developpement", 1, calc=True),
    _r("actif.B.brevets", "ACTIF", "B", "Brevets, marques, droits et valeur similaires", 1, calc=True),
    _r("actif.B.fonds", "ACTIF", "B", "Fonds commercial", 1, calc=True),
    _r("actif.B.autres", "ACTIF", "B", "Autres immobilisations incorporelles", 1, calc=True),
    # C - Immobilisations corporelles
    _r("actif.C", "ACTIF", "C", "IMMOBILISATIONS CORPORELLES (C)", 1, section=True, total=True),
    _r("actif.C.terrains", "ACTIF", "C", "Terrains", 1, calc=True, fusionne=True, porteur="actif.C"),
    _r("actif.C.constructions", "ACTIF", "C", "Constructions", 1, calc=True, fusionne=True, porteur="actif.C"),
    _r("actif.C.installations", "ACTIF", "C", "Installations techniques, materiel et outillage", 1, calc=True, fusionne=True, porteur="actif.C"),
    _r("actif.C.transport", "ACTIF", "C", "Materiel de transport", 1, calc=True, fusionne=True, porteur="actif.C"),
    _r("actif.C.mobilier", "ACTIF", "C", "Mobilier materiel de bureau et amenagement divers", 1, calc=True, fusionne=True, porteur="actif.C"),
    _r("actif.C.autres", "ACTIF", "C", "Autres immobilisations corporelles", 1, calc=True, fusionne=True, porteur="actif.C"),
    _r("actif.C.en_cours", "ACTIF", "C", "Immobilisations corporelles en cours", 1, calc=True, fusionne=True, porteur="actif.C"),
    # D - Immobilisations financieres
    _r("actif.D", "ACTIF", "D", "IMMOBILISATIONS FINANCIERES (D)", 1, section=True, total=True),
    _r("actif.D.prets", "ACTIF", "D", "Prets immobilises", 1, calc=True, fusionne=True, porteur="actif.D"),
    _r("actif.D.creances", "ACTIF", "D", "Autres creances financieres", 1, calc=True, fusionne=True, porteur="actif.D"),
    _r("actif.D.titres", "ACTIF", "D", "Titres de participation", 1, calc=True, fusionne=True, porteur="actif.D"),
    _r("actif.D.autres", "ACTIF", "D", "Autres titres immobilises", 1, calc=True, fusionne=True, porteur="actif.D"),
    # E - Ecarts de conversion
    _r("actif.E", "ACTIF", "E", "ECARTS DE CONVERSION (E)", 1, section=True, total=True),
    _r("actif.E.diminution", "ACTIF", "E", "Diminution des creances immobilisees", 1, calc=True),
    _r("actif.E.augmentation", "ACTIF", "E", "Augmentation des dettes de financement", 1, calc=True),
    _r("actif.TOTAL_I", "ACTIF", "TOTAL_I", "TOTAL I (A+B+C+D+E)", 1, total=True, total_de=("A", "B", "C", "D", "E")),
    # F - Stocks
    _r("actif.F", "ACTIF", "F", "STOCKS (F)", 1, section=True, total=True),
    _r("actif.F.marchandises", "ACTIF", "F", "Marchandises", 1, calc=True),
    _r("actif.F.matieres", "ACTIF", "F", "Matieres et fournitures consommables", 1, calc=True),
    _r("actif.F.produits_en_cours", "ACTIF", "F", "Produits en cours", 1, calc=True),
    _r("actif.F.produits_intermediaires", "ACTIF", "F", "Produits intermediaires et produits residuels", 1, calc=True),
    _r("actif.F.produits_finis", "ACTIF", "F", "Produits finis", 1, calc=True),
    # G - Creances de l'actif circulant
    _r("actif.G", "ACTIF", "G", "CREANCES DE L'ACTIF CIRCULANT (G)", 1, section=True, total=True),
    _r("actif.G.fournisseurs", "ACTIF", "G", "Fournisseurs, debiteurs avances et acomptes", 1, calc=True),
    _r("actif.G.clients", "ACTIF", "G", "Clients et comptes rattaches", 1, calc=True),
    _r("actif.G.personnel", "ACTIF", "G", "Personnel", 1, calc=True),
    _r("actif.G.etat", "ACTIF", "G", "Etat", 1, calc=True),
    _r("actif.G.associes", "ACTIF", "G", "Comptes d'associes", 1, calc=True),
    _r("actif.G.autres", "ACTIF", "G", "Autres debiteurs", 1, calc=True),
    _r("actif.G.regularisation", "ACTIF", "G", "Comptes de regularisation - actif", 1, calc=True),
    # H - Titres et valeurs de placement
    _r("actif.H", "ACTIF", "H", "TITRES ET VALEURS DE PLACEMENT (H)", 1, section=True, total=True),
    # I - Ecarts de conversion actif circulant
    _r("actif.I", "ACTIF", "I", "ECARTS DE CONVERSION - ACTIF (I)", 1, section=True, total=True),
    _r("actif.TOTAL_II", "ACTIF", "TOTAL_II", "TOTAL II (F+G+H+I)", 1, total=True, total_de=("F", "G", "H", "I")),
    # Tresorerie actif
    _r("actif.TRESO", "ACTIF", "TRESO_ACTIF", "TRESORERIE - ACTIF", 1, section=True, total=True),
    _r("actif.TRESO.cheques", "ACTIF", "TRESO_ACTIF", "Cheques et valeurs a encaisser", 1, calc=True),
    _r("actif.TRESO.banque", "ACTIF", "TRESO_ACTIF", "Banque, T.G et C.C.P.", 1, calc=True),
    _r("actif.TRESO.caisses", "ACTIF", "TRESO_ACTIF", "Caisses, regies d'avances et accreditifs", 1, calc=True),
    _r("actif.TOTAL_III", "ACTIF", "TOTAL_III", "TOTAL III", 1, total=True, total_de=("TRESO_ACTIF",)),
    _r("actif.TOTAL_GENERAL", "ACTIF", "TOTAL_GENERAL", "TOTAL GENERAL I + II + III", 1, total=True, total_de=("TOTAL_I", "TOTAL_II", "TOTAL_III")),
]


PASSIF_ROWS: list[CanonicalRow] = [
    # A - Capitaux propres
    _r("passif.A", "PASSIF", "A", "CAPITAUX PROPRES", 2, section=True),
    _r("passif.A.capital", "PASSIF", "A", "Capital social ou personnel (1)", 2, calc=True),
    _r("passif.A.moins_actionnaires", "PASSIF", "A", "Moins: actionnaires, capital souscrit non appele", 2, calc=True),
    _r("passif.A.capital_appele", "PASSIF", "A", "Capital appele", 2, memo=True),
    _r("passif.A.dont_verse", "PASSIF", "A", "dont verse", 2, memo=True),
    _r("passif.A.prime", "PASSIF", "A", "Prime d'emission, de fusion, d'apport", 2, calc=True),
    _r("passif.A.ecarts", "PASSIF", "A", "Ecarts de reevaluation", 2, calc=True),
    _r("passif.A.reserve_legale", "PASSIF", "A", "Reserves legales", 2, calc=True),
    _r("passif.A.autres_reserves", "PASSIF", "A", "Autres reserves", 2, calc=True),
    _r("passif.A.reports", "PASSIF", "A", "Reports a nouveau (2)", 2, calc=True),
    _r("passif.A.resultats_instance", "PASSIF", "A", "Resultats nets en instance d'affectation (2)", 2, calc=True),
    _r("passif.A.resultat", "PASSIF", "A", "Resultat net de l'exercice (2)", 2, calc=True),
    _r("passif.A.total", "PASSIF", "A", "TOTAL DES CAPITAUX PROPRES (A)", 2, total=True, total_de=("A",)),
    # B - Capitaux propres assimiles
    _r("passif.B", "PASSIF", "B", "CAPITAUX PROPRES ASSIMILES (B)", 2, section=True, total=True),
    _r("passif.B.subventions", "PASSIF", "B", "Subventions d'investissement", 2, calc=True),
    _r("passif.B.provisions", "PASSIF", "B", "Provisions reglementees", 2, calc=True),
    # C - Dettes de financement
    _r("passif.C", "PASSIF", "C", "DETTES DE FINANCEMENT (C)", 2, section=True, total=True),
    _r("passif.C.obligataires", "PASSIF", "C", "Emprunts obligataires", 2, calc=True, fusionne=True, porteur="passif.C"),
    _r("passif.C.autres", "PASSIF", "C", "Autres dettes de financement", 2, calc=True, fusionne=True, porteur="passif.C"),
    # D - Provisions durables
    _r("passif.D", "PASSIF", "D", "PROVISIONS DURABLES POUR RISQUES ET CHARGES (D)", 2, section=True, total=True),
    _r("passif.D.risques", "PASSIF", "D", "Provisions pour risques", 2, calc=True),
    _r("passif.D.charges", "PASSIF", "D", "Provisions pour charges", 2, calc=True),
    # E - Ecarts de conversion passif
    _r("passif.E", "PASSIF", "E", "ECARTS DE CONVERSION - PASSIF (E)", 2, section=True, total=True),
    _r("passif.E.augmentation", "PASSIF", "E", "Augmentation des creances immobilisees", 2, calc=True),
    _r("passif.E.diminution", "PASSIF", "E", "Diminution des dettes de financement", 2, calc=True),
    _r("passif.TOTAL_I", "PASSIF", "TOTAL_I", "TOTAL I (A+B+C+D+E)", 2, total=True, total_de=("A", "B", "C", "D", "E")),
    # F - Dettes du passif circulant
    _r("passif.F", "PASSIF", "F", "DETTES DU PASSIF CIRCULANT (F)", 2, section=True, total=True),
    _r("passif.F.fournisseurs", "PASSIF", "F", "Fournisseurs et comptes rattaches", 2, calc=True),
    _r("passif.F.clients", "PASSIF", "F", "Clients crediteurs, avances et acomptes", 2, calc=True),
    _r("passif.F.personnel", "PASSIF", "F", "Personnel", 2, calc=True),
    _r("passif.F.organismes", "PASSIF", "F", "Organismes sociaux", 2, calc=True),
    _r("passif.F.etat", "PASSIF", "F", "Etat", 2, calc=True),
    _r("passif.F.associes", "PASSIF", "F", "Comptes d'associes", 2, calc=True),
    _r("passif.F.autres", "PASSIF", "F", "Autres creanciers", 2, calc=True),
    _r("passif.F.regularisation", "PASSIF", "F", "Comptes de regularisation - Passif", 2, calc=True),
    # G - Autres provisions
    _r("passif.G", "PASSIF", "G", "AUTRES PROVISIONS POUR RISQUES ET CHARGES (G)", 2, section=True, total=True),
    # H - Ecarts de conversion passif circulant
    _r("passif.H", "PASSIF", "H", "ECARTS DE CONVERSION - PASSIF (H)", 2, section=True, total=True),
    _r("passif.TOTAL_II", "PASSIF", "TOTAL_II", "TOTAL II (F+G+H)", 2, total=True, total_de=("F", "G", "H")),
    # Tresorerie passif
    _r("passif.TRESO", "PASSIF", "TRESO_PASSIF", "TRESORERIE - PASSIF", 2, section=True, total=True),
    _r("passif.TRESO.escompte", "PASSIF", "TRESO_PASSIF", "Credit d'escompte", 2, calc=True),
    _r("passif.TRESO.tresorerie", "PASSIF", "TRESO_PASSIF", "Credit de tresorerie", 2, calc=True),
    _r("passif.TRESO.banques", "PASSIF", "TRESO_PASSIF", "Banques (soldes crediteurs)", 2, calc=True),
    _r("passif.TOTAL_III", "PASSIF", "TOTAL_III", "TOTAL III", 2, total=True, total_de=("TRESO_PASSIF",)),
    _r("passif.TOTAL_GENERAL", "PASSIF", "TOTAL_GENERAL", "TOTAL GENERAL I + II + III", 2, total=True, total_de=("TOTAL_I", "TOTAL_II", "TOTAL_III")),
]


ALL_ROWS: list[CanonicalRow] = ACTIF_ROWS + PASSIF_ROWS

ROW_BY_ID: dict[str, CanonicalRow] = {r.id: r for r in ALL_ROWS}


def _block(name: str, page: int, rows: list[CanonicalRow], crop: tuple[float, float, float, float]) -> dict:
    return {"name": name, "page": page, "rows": rows, "crop": crop}


#: Blocs envoyes au VLM.  Un bloc = une rubrique (ou un petit groupe de
#: lignes).  Les crops sont volontairement serres : le modele 3B "decale" les
#: montants d'une ligne quand le bloc contient trop de lignes.
#:
#: Pour les rubriques dont la cellule de montants est fusionnee (A, C, D de
#: l'actif ; C du passif), on n'envoie QUE la ligne d'en-tete : les lignes de
#: detail doivent rester null (regle de fidelite au document).
BLOCKS: list[dict] = [
    # ------------------------------- ACTIF -------------------------------
    _block("actif_A", 1, [r for r in ACTIF_ROWS if r.id == "actif.A"], (0.030, 0.068, 0.985, 0.102)),
    _block("actif_B", 1, [r for r in ACTIF_ROWS if r.rubrique == "B"], (0.030, 0.158, 0.985, 0.240)),
    _block("actif_C", 1, [r for r in ACTIF_ROWS if r.id == "actif.C"], (0.030, 0.228, 0.985, 0.258)),
    _block("actif_D", 1, [r for r in ACTIF_ROWS if r.id == "actif.D"], (0.030, 0.358, 0.985, 0.390)),
    _block("actif_E", 1, [r for r in ACTIF_ROWS if r.rubrique == "E"], (0.030, 0.452, 0.985, 0.510)),
    _block("actif_TI", 1, [r for r in ACTIF_ROWS if r.id == "actif.TOTAL_I"], (0.030, 0.498, 0.985, 0.528)),
    _block("actif_F", 1, [r for r in ACTIF_ROWS if r.rubrique == "F"], (0.030, 0.532, 0.985, 0.628)),
    _block("actif_G", 1, [r for r in ACTIF_ROWS if r.rubrique == "G"], (0.030, 0.615, 0.985, 0.762)),
    _block("actif_HI", 1, [r for r in ACTIF_ROWS if r.rubrique in {"H", "I"}], (0.030, 0.750, 0.985, 0.800)),
    _block("actif_TII", 1, [r for r in ACTIF_ROWS if r.id == "actif.TOTAL_II"], (0.030, 0.790, 0.985, 0.818)),
    _block("actif_TRESO", 1, [r for r in ACTIF_ROWS if r.rubrique == "TRESO_ACTIF"], (0.030, 0.808, 0.985, 0.880)),
    _block("actif_TIII", 1, [r for r in ACTIF_ROWS if r.id == "actif.TOTAL_III"], (0.030, 0.872, 0.985, 0.900)),
    _block("actif_TG", 1, [r for r in ACTIF_ROWS if r.id == "actif.TOTAL_GENERAL"], (0.030, 0.893, 0.985, 0.922)),
    # ------------------------------- PASSIF ------------------------------
    _block(
        "passif_A1",
        2,
        [r for r in PASSIF_ROWS if r.id in {
            "passif.A", "passif.A.capital", "passif.A.moins_actionnaires",
            "passif.A.capital_appele", "passif.A.dont_verse", "passif.A.prime", "passif.A.ecarts",
        }],
        (0.030, 0.040, 0.985, 0.155),
    ),
    _block(
        "passif_A2",
        2,
        [r for r in PASSIF_ROWS if r.id in {
            "passif.A.reserve_legale", "passif.A.autres_reserves", "passif.A.reports",
            "passif.A.resultats_instance", "passif.A.resultat", "passif.A.total",
        }],
        (0.030, 0.155, 0.985, 0.260),
    ),
    _block("passif_B", 2, [r for r in PASSIF_ROWS if r.rubrique == "B"], (0.030, 0.252, 0.985, 0.282)),
    _block("passif_C", 2, [r for r in PASSIF_ROWS if r.id == "passif.C"], (0.030, 0.304, 0.985, 0.333)),
    _block("passif_D", 2, [r for r in PASSIF_ROWS if r.rubrique == "D"], (0.030, 0.355, 0.985, 0.382)),
    _block("passif_E", 2, [r for r in PASSIF_ROWS if r.rubrique == "E"], (0.030, 0.408, 0.985, 0.438)),
    _block("passif_TI", 2, [r for r in PASSIF_ROWS if r.id == "passif.TOTAL_I"], (0.030, 0.463, 0.985, 0.492)),
    _block(
        "passif_F1",
        2,
        [r for r in PASSIF_ROWS if r.id in {
            "passif.F", "passif.F.fournisseurs", "passif.F.clients", "passif.F.personnel", "passif.F.organismes",
        }],
        (0.030, 0.480, 0.985, 0.578),
    ),
    _block(
        "passif_F2",
        2,
        [r for r in PASSIF_ROWS if r.id in {
            "passif.F.etat", "passif.F.associes", "passif.F.autres", "passif.F.regularisation",
        }],
        (0.030, 0.560, 0.985, 0.646),
    ),
    _block("passif_GH", 2, [r for r in PASSIF_ROWS if r.rubrique in {"G", "H"}], (0.030, 0.630, 0.985, 0.680)),
    _block("passif_TII", 2, [r for r in PASSIF_ROWS if r.id == "passif.TOTAL_II"], (0.030, 0.672, 0.985, 0.700)),
    _block("passif_TRESO", 2, [r for r in PASSIF_ROWS if r.rubrique == "TRESO_PASSIF"], (0.030, 0.690, 0.985, 0.765)),
    _block("passif_TIII", 2, [r for r in PASSIF_ROWS if r.id == "passif.TOTAL_III"], (0.030, 0.756, 0.985, 0.785)),
    _block("passif_TG", 2, [r for r in PASSIF_ROWS if r.id == "passif.TOTAL_GENERAL"], (0.030, 0.776, 0.985, 0.805)),
]

BLOCK_BY_NAME = {b["name"]: b for b in BLOCKS}


def rows_for_block(name: str) -> list[CanonicalRow]:
    return BLOCK_BY_NAME[name]["rows"]


def rows_for_cote(cote: Cote) -> list[CanonicalRow]:
    return ACTIF_ROWS if cote == "ACTIF" else PASSIF_ROWS
