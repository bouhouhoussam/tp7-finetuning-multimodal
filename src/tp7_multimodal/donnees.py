"""Données du TP7 : chargement des factures, prompt et format SFT (image, prompt, completion)."""

import json
from pathlib import Path

from datasets import Dataset, Image

# Dossiers du projet (fonctionne quel que soit le dossier de lancement)
RACINE = Path(__file__).resolve().parents[2]
FACTURES = RACINE / "data" / "factures"
RESULTATS = RACINE / "resultats"
DOCS = RACINE / "docs"

MODELE = "Qwen/Qwen2.5-VL-3B-Instruct"
PARTITIONS = ["train", "validation", "test"]
SEED = 42

# Prompt du prof, repris mot pour mot pour que les résultats soient comparables
SYSTEM_PROMPT = """
Tu es un assistant spécialisé dans l'extraction de données
structurées à partir d'images de factures.

Règles obligatoires :
- Retourne uniquement un objet JSON valide.
- Ne génère jamais de balises Markdown.
- N'ajoute aucune explication ni commentaire.
- Utilise le format AAAA-MM-JJ pour les dates.
- Utilise des nombres JSON pour les montants et les quantités.
- Utilise le point comme séparateur décimal.
- N'utilise aucun séparateur de milliers.
- Respecte les accents et la casse.
- Ne génère aucune information inexistante dans la facture.

L'objet JSON doit contenir les clés suivantes dans cet ordre :
numero, date, date_echeance, mode_paiement, devise,
fournisseur, client, lignes(lignes(designation,quantite,prix_unitaire_ht,montant_ht)), total_ht, taux_tva,
montant_tva, total_ttc.

Les objets fournisseur et client contiennent :
nom, adresse, ville.

Chaque élément de lignes contient :
designation, quantite, prix_unitaire_ht, montant_ht.

Respecte l'ordre des articles de la facture.
"""
USER_PROMPT = "Extrais les données de cette facture."

# Conversation envoyée au modèle : consignes système, puis image et demande
QUESTION = [
    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    {
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}],
    },
]


def charger_factures(sans_doublons=True):
    """Lit les trois fichiers JSONL et renvoie {partition: [{image, label}, ...]}."""
    donnees = {}
    for partition in PARTITIONS:
        # encoding="utf-8" est indispensable sous Windows (accents)
        with (FACTURES / f"{partition}.jsonl").open(encoding="utf-8") as f:
            lignes = [json.loads(ligne) for ligne in f if ligne.strip()]
        if sans_doublons:
            # une image = un exemple (facture_00184 apparaît 3 fois dans train.jsonl)
            lignes = list({ligne["image"]: ligne for ligne in lignes}.values())
        donnees[partition] = lignes
    return donnees


def en_json(label):
    """JSON compact : c'est le texte exact que le modèle doit apprendre à écrire."""
    return json.dumps(label, ensure_ascii=False, separators=(",", ":"))


def vers_sft(lignes):
    """Transforme les factures en exemples image + prompt + completion pour SFTTrainer."""
    exemples = [
        {
            "image": str(FACTURES / ligne["image"]),
            "prompt": QUESTION,
            "completion": [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": en_json(ligne["label"])}],
                }
            ],
        }
        for ligne in lignes
    ]
    return Dataset.from_list(exemples).cast_column("image", Image())
