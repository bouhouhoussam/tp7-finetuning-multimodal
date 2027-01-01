"""Métriques du TP7 : comparaison du JSON prédit avec le JSON attendu, champ par champ."""

import json
import re
from datetime import datetime

import pandas as pd

DATES = ("date", "date_echeance")
NOMBRES = ("quantite", "prix_unitaire_ht", "montant_ht", "total_ht", "taux_tva", "montant_tva", "total_ttc")
METRIQUES = ["JSON strict", "Champs exacts", "Facture exacte", "Numéro exact", "TTC exact", "Lignes exactes"]


def interdit(constante):
    """NaN et Infinity sont acceptés par Python mais ne sont pas du JSON valide."""
    raise ValueError(f"constante interdite en JSON : {constante}")


def lire_json(texte):
    """Renvoie (objet, strict). strict = la réponse entière est du JSON, sans texte autour."""
    texte = texte.strip()
    try:
        objet = json.loads(texte, parse_constant=interdit)
        return (objet, True) if isinstance(objet, dict) else (None, False)
    except ValueError:
        pass
    # Repli : on récupère l'objet JSON au milieu du texte (balises Markdown, commentaire...)
    trouve = re.search(r"\{.*\}", texte, re.DOTALL)
    if trouve:
        try:
            return json.loads(trouve.group(0), parse_constant=interdit), False
        except ValueError:
            pass
    return None, False


def feuilles(x, chemin=()):
    """Met un JSON imbriqué à plat : {('client', 'ville'): ('str', 'Fès'), ...}."""
    if isinstance(x, (dict, list)) and x:
        elements = x.items() if isinstance(x, dict) else enumerate(x)
        return {k: v for cle, y in elements for k, v in feuilles(y, chemin + (cle,)).items()}
    genre = "nombre" if type(x) in (int, float) else type(x).__name__
    return {chemin: (genre, x)}


def normaliser(x, cle=None):
    """Accepte les écritures équivalentes : 06/08/2025 = 2025-08-06, '1 430,88' = 1430.88."""
    if isinstance(x, dict):
        return {k: normaliser(v, k) for k, v in x.items()}
    if isinstance(x, list):
        return [normaliser(v) for v in x]
    if not isinstance(x, str):
        return x
    if cle in DATES:
        try:
            return datetime.strptime(x.strip(), "%d/%m/%Y").date().isoformat()
        except ValueError:
            return x
    if cle in NOMBRES:
        s = x.strip()
        if cle == "taux_tva":
            s = s.removesuffix("%").strip()
        if re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+)(?:[.,][0-9]+)?", s):
            return float("".join(s.split()).replace(",", "."))
    return x


def calculer_scores(attendu, texte, tolerant=True):
    """Six scores entre 0 et 1 pour une facture. Une réponse illisible vaut 0 partout."""
    predit, strict = lire_json(texte)
    if predit is None:
        return dict.fromkeys(METRIQUES, 0.0)
    if tolerant:
        attendu, predit = normaliser(attendu), normaliser(predit)
    a, b = feuilles(attendu), feuilles(predit)
    justes = {k for k in a.keys() & b.keys() if a[k] == b[k]}
    return {
        "JSON strict": float(strict),
        "Champs exacts": len(justes) / len(a.keys() | b.keys()),
        "Facture exacte": float(a == b),
        "Numéro exact": float(("numero",) in justes),
        "TTC exact": float(("total_ttc",) in justes),
        "Lignes exactes": float(feuilles(attendu["lignes"]) == feuilles(predit.get("lignes"))),
    }


def evaluer(predictions, tolerant=True):
    """Tableau des scores : une ligne par facture. predictions = [{image, attendu, texte}, ...]."""
    scores = [calculer_scores(p["attendu"], p["texte"], tolerant) for p in predictions]
    return pd.DataFrame(scores, index=[p["image"] for p in predictions])


def erreurs(predictions, tolerant=True):
    """Liste les champs faux, avec la valeur attendue et la valeur prédite."""
    liste = []
    for p in predictions:
        predit, _ = lire_json(p["texte"])
        attendu = p["attendu"]
        if predit is None:
            liste.append({"image": p["image"], "champ": "(JSON illisible)", "attendu": "", "predit": p["texte"][:80]})
            continue
        if tolerant:
            attendu, predit = normaliser(attendu), normaliser(predit)
        a, b = feuilles(attendu), feuilles(predit)
        for k in sorted(a.keys() | b.keys(), key=str):
            if a.get(k) != b.get(k):
                valeurs = [d[k][1] if k in d else "(absent)" for d in (a, b)]
                liste.append({"image": p["image"], "champ": ".".join(map(str, k)), "attendu": valeurs[0], "predit": valeurs[1]})
    return pd.DataFrame(liste, columns=["image", "champ", "attendu", "predit"])


def verifier_calculs(predit, tolerance=0.02):
    """Contrôle métier, sans connaître la bonne réponse : renvoie la liste des calculs qui ne tombent pas juste."""
    if not isinstance(predit, dict):
        return ["JSON illisible"]
    p, alertes = normaliser(predit), []
    try:
        for i, l in enumerate(p["lignes"], 1):
            if abs(l["quantite"] * l["prix_unitaire_ht"] - l["montant_ht"]) > tolerance:
                alertes.append(f"ligne {i} : quantité x prix != montant")
        if abs(sum(l["montant_ht"] for l in p["lignes"]) - p["total_ht"]) > tolerance:
            alertes.append("somme des lignes != total HT")
        if abs(p["total_ht"] * p["taux_tva"] / 100 - p["montant_tva"]) > tolerance:
            alertes.append("total HT x taux != TVA")
        if abs(p["total_ht"] + p["montant_tva"] - p["total_ttc"]) > tolerance:
            alertes.append("HT + TVA != TTC")
    except (KeyError, TypeError) as e:
        alertes.append(f"champ absent ou de mauvais type : {e}")
    return alertes
