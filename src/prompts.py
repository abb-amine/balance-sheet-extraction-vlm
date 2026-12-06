"""Prompts : role systeme, contraintes, checklist et few-shot.

Techniques appliquees (cf. rapport d'evaluation) :
1. role systeme explicite (expert-comptable CGNC) ;
2. contraintes de lecture (colonnes, cases vides, unites, signe) ;
3. checklist fermee des postes + enum dans le JSON Schema ;
4. few-shot textuel (format de sortie, pas de valeurs du document) ;
5. JSON mode / decodage contraint cote moteur (Ollama ``format``).
"""

from __future__ import annotations

from .canonical import CanonicalRow, Cote

SYSTEM_PROMPT = """Tu es un expert-comptable marocain, specialiste du plan comptable general marocain (CGNC) et de la lecture de bilans scannes.
Ta tache est de TRANSCRIRE des montants, pas de les calculer ni de les corriger.
Tu ne dois jamais inventer un chiffre : si une case est vide, blanche, rayee ou illisible, tu renvoies null.
Tu reponds uniquement par un objet JSON conforme au schema impose, sans texte avant ni apres."""


def _columns(cote: Cote) -> str:
    if cote == "ACTIF":
        return (
            "Colonnes de gauche a droite :\n"
            "  1. Brut (montant brut de l'exercice N)\n"
            "  2. Amortissements et provisions (exercice N)\n"
            "  3. Net (exercice N) = Brut - Amortissements\n"
            "  4. Exercice precedent - Net (exercice N-1)\n"
            "La colonne 4 est souvent vide pour les lignes de detail : dans ce cas null."
        )
    return (
        "Colonnes de gauche a droite :\n"
        "  1. Exercice (montant net de l'exercice N)\n"
        "  2. Exercice precedent (montant net de l'exercice N-1)\n"
        "Il n'y a ni colonne Brut ni colonne Amortissements au passif."
    )


def _few_shot(cote: Cote) -> str:
    if cote == "ACTIF":
        return """EXEMPLE DE FORMAT (valeurs fictives, ne pas recopier) :
{"lignes":[
  {"poste":"Terrains","brut":150000.0,"amortissements":null,"montant_net_n":150000.0,"montant_net_n1":150000.0},
  {"poste":"Constructions","brut":90000.0,"amortissements":30000.0,"montant_net_n":60000.0,"montant_net_n1":75000.0},
  {"poste":"Installations techniques, materiel et outillage","brut":null,"amortissements":null,"montant_net_n":null,"montant_net_n1":null}
]}"""
    return """EXEMPLE DE FORMAT (valeurs fictives, ne pas recopier) :
{"lignes":[
  {"poste":"Capital social ou personnel (1)","montant_net_n":100000.0,"montant_net_n1":100000.0},
  {"poste":"Reports a nouveau (2)","montant_net_n":-2500.0,"montant_net_n1":null},
  {"poste":"Emprunts obligataires","montant_net_n":null,"montant_net_n1":null}
]}"""


def build_block_prompt(
    block_name: str,
    cote: Cote,
    rows: list[CanonicalRow],
    meta: dict | None = None,
) -> str:
    contexte = ""
    if meta:
        contexte = (
            f"Document : {meta.get('raison_sociale') or 'inconnu'} ; "
            f"exercice {meta.get('exercice_debut') or '?'} au {meta.get('exercice_fin') or '?'} ; "
            f"modele {meta.get('modele') or 'Normal'}.\n"
        )

    checklist = "\n".join(f"{i + 1:02d}. {row.poste}" for i, row in enumerate(rows))
    return f"""IMAGE : extrait du bilan marocain (CGNC), {block_name}.
{contexte}
COTE : {cote}
{_columns(cote)}

REGLES DE LECTURE
- Retourne EXACTEMENT {len(rows)} objets dans "lignes", un par poste de la CHECKLIST ci-dessous, dans le meme ordre.
- Recopie le libelle du poste tel qu'il figure dans la checklist (le champ "poste" doit etre l'un de ces libelles).
- Transcris les montants tels qu'ils sont imprimes, chiffre par chiffre. Ne calcule pas, n'arrondis pas, ne corrige pas.
- Une case vide, blanche, rayee ou sans montant => null (ne mets pas 0).
- Un montant negatif est possible (ex. reports a nouveau debiteurs) : conserve le signe moins.
- Les montants sont en dirhams (MAD), sans decimales implicites. S'il est indique "en milliers", multiplie par 1000.
- Attention aux lignes d'en-tete de rubrique (A, B, C...) : elles portent parfois le sous-total de la rubrique ; lis-le dans les colonnes, sans le confondre avec le total general.
- CERTAINES CELLULES DE MONTANTS SONT FUSIONNEES verticalement sur plusieurs lignes de detail (rubriques A, C et D de l'actif ; rubrique C du passif). Le montant est alors imprime une seule fois, sur la ligne d'en-tete de rubrique. Recopie-le sur cette ligne d'en-tete et mets null sur TOUTES les lignes de detail fusionnees : ne repartis pas et ne duplique jamais ce montant.
- Attention aux colonnes : le Net n'est PAS le Brut ; l'exercice precedent n'est PAS l'exercice courant.
- Ne recopie jamais un montant d'une autre ligne pour remplir une case vide : utilise null.
- Les lignes TOTAL I, TOTAL II, TOTAL III et TOTAL GENERAL sont des totaux imprimes : recopie-les, ne les recalcule pas.

CHECKLIST DES POSTES ({len(rows)} lignes)
{checklist}

{_few_shot(cote)}

Reponds avec un unique objet JSON {{"lignes": [...]}} contenant {len(rows)} elements."""


def build_row_prompt(row: CanonicalRow, cote: Cote, meta: dict | None = None) -> str:
    """Prompt pour une **unique** ligne du bilan.

    L'image est un bandeau horizontal : un seul libelle et, dans les colonnes
    de droite, les montants de cette ligne.  Ce format supprime le probleme
    d'alignement vertical du VLM (il n'y a plus de ligne voisine a confondre).
    """

    contexte = ""
    if meta:
        contexte = (
            f"Document : {meta.get('raison_sociale') or 'inconnu'} ; "
            f"exercice {meta.get('exercice_debut') or '?'} au {meta.get('exercice_fin') or '?'}.\n"
        )
    if cote == "ACTIF":
        exemple = (
            '{"lignes":[{"poste":"%s","brut":...,"amortissements":...,'
            '"montant_net_n":...,"montant_net_n1":...}]}' % row.poste
        )
    else:
        exemple = (
            '{"lignes":[{"poste":"%s","montant_net_n":...,"montant_net_n1":...}]}' % row.poste
        )
    return f"""IMAGE : un bandeau horizontal extrait d'un bilan marocain (CGNC).
{contexte}
COTE : {cote}
POSTE A LIRE : "{row.poste}" (rubrique {row.rubrique})

{_columns(cote)}

REGLES DE LECTURE
- L'image ne contient qu'UNE ligne utile. Un libelle voisin peut apparaitre en haut ou en bas du bandeau : ignore-le.
- Les montants de ce poste sont imprimes dans les colonnes de droite, a hauteur du libelle ou legerement au-dessus/en dessous.
- Il y a au plus UN montant par colonne. Recopie-le chiffre par chiffre, sans le calculer ni l'arrondir.
- Si une colonne est vide, blanche ou rayee, mets null (jamais 0).
- Si le montant est imprime a gauche du tableau (cas particulier "dont verse"), lis-le quand meme.
- Un montant negatif garde son signe moins.
- Ne recopie jamais le montant d'une autre ligne : en cas de doute, mets null.

Reponds avec un unique objet JSON contenant EXACTEMENT 1 element, de la forme :
{exemple}"""


_CELL_LABELS: dict[str, str] = {
    "brut": "Brut de l'exercice N",
    "amortissements": "Amortissements et provisions de l'exercice N",
    "montant_net_n": "Montant net de l'exercice N",
    "montant_net_n1": "Montant net de l'exercice precedent (N-1)",
}


def build_cell_prompt(
    row: CanonicalRow,
    cote: Cote,
    field: str,
    meta: dict | None = None,
) -> str:
    """Prompt pour **une seule cellule** (une ligne x une colonne).

    C'est la variante la plus contrainte : l'image ne contient qu'un
    nombre, la tache se reduit a de l'OCR de chiffres.  Elle supprime d'un
    coup les deux erreurs observees aux niveaux bloc et ligne (decalage
    vertical d'une ligne, confusion entre colonnes).

    Le modele doit *transcrire une chaine de caracteres*, pas raisonner sur
    un montant : les essais montrent que la formulation "transcris tous les
    caracteres" est nettement plus fiable que "quel est le montant" (le
    modele se met alors a arrondir, traduire en lettres ou inventer).
    """

    contexte = ""
    if meta:
        contexte = (
            f"Document : {meta.get('raison_sociale') or 'inconnu'} ; "
            f"exercice {meta.get('exercice_debut') or '?'} au {meta.get('exercice_fin') or '?'}.\n"
        )
    colonne = _CELL_LABELS.get(field, field)
    return f"""IMAGE : une cellule de montant isolee, decoupee dans un bilan marocain (CGNC) scanne.
{contexte}COTE : {cote}
POSTE : "{row.poste}" (rubrique {row.rubrique})
COLONNE : {colonne}

TACHE D'OCR
- Transcris la suite de caracteres imprimee dans l'image, EXACTEMENT, de gauche a droite, sans en oublier et sans en inventer.
- Cette suite est un nombre : chiffres, espaces de milliers, virgule decimale, signe moins eventuel.
- Ne calcule pas, n'arrondis pas, n'ecris pas le nombre en lettres, ne convertis pas en euros.
- Ne transcris pas les traits du tableau ni le bruit du scan.
- Si l'image ne contient aucun chiffre lisible (case vide, hachure, tache), renvoie null.

Reponds par un unique objet JSON de la forme : {{"texte": "11 541.59"}} ou {{"texte": null}}."""


def build_idf_prompt() -> str:
    """Prompt dedie a l'identifiant fiscal (8 chiffres, zone isolee).

    L'identifiant est lu dans un crop dedie : demande dans le meme appel que
    les autres metadonnees, il est souvent confondu avec l'exercice ou les
    chiffres voisins.  Isole et formule comme une tache de lecture de huit
    chiffres, il est lu sans erreur.
    """

    return """IMAGE : la ligne "Id. fiscal : NNNNNNNN" d'un bilan marocain.
Transcris UNIQUEMENT le nombre a 8 chiffres qui suit "Id. fiscal".
Ne recopie ni le libelle, ni les espaces, ni les dates.
Reponds par un unique objet JSON de la forme : {"identifiant_fiscal": "12345678"}."""


def build_metadata_prompt() -> str:
    return """IMAGE : en-tete d'un bilan marocain.
Lis uniquement les metadonnees visibles dans l'en-tete.
- raison_sociale : nom de la societe, en haut a gauche (ex. "GHALINA RENT CAR")
- identifiant_fiscal : en haut a DROITE, juste apres "Id. fiscal" ; recopie les 8 chiffres, sans espaces
- exercice_debut / exercice_fin : dates au format YYYY-MM-DD (ligne "Exercice du ... au ...")
- modele : "Normal" ou "Simplifie"
Si une information est absente ou illisible, mets null.
Reponds uniquement par un objet JSON avec les cles demandees."""
