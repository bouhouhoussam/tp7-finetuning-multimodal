"""Crée 12 factures fictives jamais vues par le modèle, en trois groupes de 4.

- meme_modele   : même mise en page que le dataset, mais sociétés et articles nouveaux
- autre_modele  : deux autres mises en page, autres devises, taux de TVA et dates en lettres
- photo         : 4 des factures précédentes, penchées, floues et bruitées comme une photo
"""

import json
from datetime import date

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from tp7_multimodal.donnees import RACINE, SEED

NOUVELLES = RACINE / "data" / "nouvelles"
POLICES = "C:/Windows/Fonts/"
LARGEUR, HAUTEUR = 1200, 1697
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


def facture(numero, jour, echeance, paiement, devise, tva, fournisseur, client, articles):
    """Construit le JSON attendu ; les montants sont calculés en centimes pour être exacts."""
    lignes, total = [], 0
    for designation, quantite, prix in articles:
        montant = quantite * round(prix * 100)
        total += montant
        lignes.append({"designation": designation, "quantite": quantite,
                       "prix_unitaire_ht": prix, "montant_ht": montant / 100})
    taxe = round(total * tva / 100)
    societe = lambda s: dict(zip(("nom", "adresse", "ville"), s))
    return {"numero": numero, "date": jour, "date_echeance": echeance, "mode_paiement": paiement,
            "devise": devise, "fournisseur": societe(fournisseur), "client": societe(client), "lignes": lignes,
            "total_ht": total / 100, "taux_tva": tva, "montant_tva": taxe / 100, "total_ttc": (total + taxe) / 100}


MEMES = [
    facture("FAC-2027-00901", "2027-01-04", "2027-02-03", "Virement", "MAD", 20,
            ("Bravila Équipement SARL", "18, rue du Phare", "Essaouira"), ("Nordane Industrie SARL", "77, avenue de l’Atlas", "Ifrane"),
            [("Pompe centrifuge", 2, 4380.75), ("Joint torique", 40, 6.35), ("Filtre à huile", 12, 84.9)]),
    facture("FAC-2027-00902", "2027-01-11", "2027-03-12", "Chèque", "MAD", 20,
            ("Ozelia Santé SARL", "203, boulevard du Port", "Larache"), ("Clinique Tamina SARL", "9, rue des Pins", "Settat"),
            [("Tensiomètre électronique", 6, 689.0), ("Gants nitrile, boîte de 100", 35, 72.45)]),
    facture("FAC-2027-00903", "2027-02-19", "2027-04-05", "Espèces", "MAD", 20,
            ("Mirleva Bureau SARL", "54, avenue des Dunes", "Dakhla"), ("Sofrane Édition SARL", "131, rue de l’Oasis", "Errachidia"),
            [("Fauteuil ergonomique", 11, 1849.99), ("Lampe d’architecte", 11, 312.5), ("Agrafeuse", 25, 41.8),
             ("Destructeur de documents", 1, 2975.0), ("Ramette A3", 30, 96.25)]),
    facture("FAC-2027-00904", "2027-03-30", "2027-05-29", "Virement", "MAD", 20,
            ("Kelmora Réseaux SARL", "300, rue de l’Horizon", "Tiznit"), ("Halvira Transport SARL", "6, boulevard des Oliviers", "Taza"),
            [("Commutateur 24 ports", 4, 3120.6), ("Point d’accès Wi-Fi", 14, 1268.4), ("Câble fibre 30 m", 22, 187.15),
             ("Baie de brassage", 1, 7999.9), ("Onduleur 1500 VA", 3, 2410.0), ("Module SFP", 16, 334.05), ("Panneau de brassage", 5, 455.55)]),
]
AUTRES = [
    facture("2027/0417", "2027-01-15", "2027-02-14", "Carte bancaire", "EUR", 10,
            ("Atelier Brumaire", "12, quai des Lanternes", "Nantes"), ("Maison Solvane", "45, rue du Moulin", "Angers"),
            [("Table en chêne", 1, 1290.0), ("Chaise pliante", 8, 47.9), ("Nappe en lin", 3, 64.5)]),
    facture("2027/0418", "2027-02-02", "2027-03-04", "Virement", "EUR", 20,
            ("Studio Calvenne", "8, impasse des Tilleuls", "Lille"), ("Éditions Morvane", "27, place du Marché", "Reims"),
            [("Création de logo", 1, 1450.0), ("Affiche A2 couleur", 120, 3.85), ("Carte de visite", 500, 0.12), ("Bannière web", 6, 210.0)]),
    facture("KV-88213", "2027-04-08", "2027-05-08", "Prélèvement", "MAD", 14,
            ("Transvaro Fret", "Zone industrielle, lot 42", "Kénitra"), ("Agro Selvina", "Route nationale 1, km 9", "Larache"),
            [("Transport palettes", 26, 215.0), ("Location chariot", 3, 840.5), ("Frais de dossier", 1, 150.0)]),
    facture("KV-88240", "2027-04-21", "2027-06-20", "Chèque", "MAD", 7,
            ("Hydro Maziral", "5, rue de la Source", "Azrou"), ("Ferme Tilvane", "Douar Aït Selma", "Khénifra"),
            [("Tuyau d’irrigation 50 m", 9, 389.9), ("Goutteur réglable", 400, 2.15), ("Vanne manuelle", 18, 58.75),
             ("Programmateur", 2, 1120.0), ("Raccord rapide", 75, 11.4)]),
]


def police(taille, gras=False, famille="arial"):
    fichiers = {"arial": ("arial.ttf", "arialbd.ttf"), "times": ("times.ttf", "timesbd.ttf")}
    return ImageFont.truetype(POLICES + fichiers[famille][gras], taille)


def montant(x):
    """1138.5 -> '1 138,50'"""
    return f"{x:,.2f}".replace(",", " ").replace(".", ",")


def jour_court(iso):
    return date.fromisoformat(iso).strftime("%d/%m/%Y")


def jour_long(iso):
    d = date.fromisoformat(iso)
    return f"{d.day} {MOIS[d.month - 1]} {d.year}"


def page():
    im = Image.new("RGB", (LARGEUR, HAUTEUR), "white")
    d = ImageDraw.Draw(im)

    def ecrire(x, y, texte, taille, gras=False, couleur="#14212b", droite=False, famille="arial"):
        d.text((x, y), str(texte), font=police(taille, gras, famille), fill=couleur, anchor="ra" if droite else "la")

    return im, d, ecrire


def dessiner_meme_modele(f):
    """Copie de la mise en page verte du dataset."""
    vert = "#006a60"
    im, d, t = page()
    d.rectangle((0, 0, LARGEUR, 14), fill=vert)
    t(80, 72, "FACTURE", 62, True, vert)
    t(1120, 92, f["numero"], 35, True, vert, droite=True)
    d.rectangle((80, 238, 1120, 355), fill="#e6f4f0")
    infos = [(104, "DATE DE FACTURE", jour_court(f["date"])), (456, "ÉCHÉANCE", jour_court(f["date_echeance"])),
             (817, "RÈGLEMENT", f["mode_paiement"])]
    for x, nom, valeur in infos:
        t(x, 262, nom, 19, True, vert)
        t(x, 298, valeur, 27, True)
    for x, nom, s in [(80, "FOURNISSEUR", f["fournisseur"]), (630, "CLIENT", f["client"])]:
        t(x, 414, nom, 19, True, vert)
        t(x, 456, s["nom"], 31, True)
        t(x, 508, s["adresse"], 25)
        t(x, 548, s["ville"], 25)
    d.rectangle((80, 654, 1120, 724), fill=vert)
    t(102, 673, "Désignation", 23, True, "white")
    for x, nom in [(648, "Qté"), (870, "Prix unitaire HT"), (1098, "Montant HT")]:
        t(x, 673, nom, 23, True, "white", droite=True)
    y = 724
    for i, l in enumerate(f["lignes"]):
        if i % 2:
            d.rectangle((80, y, 1120, y + 75), fill="#f4f6f8")
        t(102, y + 20, l["designation"], 25)
        for x, v in [(648, l["quantite"]), (870, montant(l["prix_unitaire_ht"])), (1098, montant(l["montant_ht"]))]:
            t(x, y + 20, v, 25, droite=True)
        y += 75
    d.line((80, y + 2, 1120, y + 2), fill=vert, width=4)
    t(80, y + 54, f"Devise : {f['devise']}", 23, True, vert)
    for i, (nom, v) in enumerate([("Total HT", f["total_ht"]), (f"TVA ({f['taux_tva']} %)", f["montant_tva"])]):
        t(606, y + 62 + 72 * i, nom, 25)
        t(1098, y + 62 + 72 * i, montant(v), 25, droite=True)
    d.rectangle((585, y + 190, 1120, y + 267), fill=vert)
    t(606, y + 206, "Total TTC", 31, True, "white")
    t(1098, y + 206, montant(f["total_ttc"]), 31, True, "white", droite=True)
    t(80, 1603, "DOCUMENT FICTIF   /   SANS VALEUR COMMERCIALE", 18, True, vert)
    t(1120, 1603, "1 / 1", 18, True, vert, droite=True)
    return im


def dessiner_moderne(f):
    """Bandeau bleu à gauche, dates en lettres, quantité en première colonne."""
    bleu = "#274690"
    im, d, t = page()
    d.rectangle((0, 0, 330, HAUTEUR), fill=bleu)
    t(40, 90, "Facture", 58, True, "white")
    blocs = [("N°", f["numero"]), ("Émise le", jour_long(f["date"])), ("À régler avant le", jour_long(f["date_echeance"])),
             ("Paiement", f["mode_paiement"]), ("Monnaie", f["devise"])]
    for i, (nom, v) in enumerate(blocs):
        t(40, 230 + 110 * i, nom, 21, couleur="#c9d4ee")
        t(40, 260 + 110 * i, v, 27, True, "white")
    for y, nom, s in [(90, "De", f["fournisseur"]), (290, "À l’attention de", f["client"])]:
        t(390, y, nom, 21, couleur="#6b7280")
        t(390, y + 32, s["nom"], 34, True)
        t(390, y + 80, f"{s['adresse']}, {s['ville']}", 24)
    y = 540
    for x, nom, droite in [(390, "Qté", False), (480, "Description", False), (950, "P.U. HT", True), (1150, "Total HT", True)]:
        t(x, y, nom, 22, True, bleu, droite)
    d.line((390, y + 40, 1150, y + 40), fill=bleu, width=3)
    for l in f["lignes"]:
        y += 68
        t(390, y, l["quantite"], 25)
        t(480, y, l["designation"], 25)
        t(950, y, montant(l["prix_unitaire_ht"]), 25, droite=True)
        t(1150, y, montant(l["montant_ht"]), 25, droite=True)
        d.line((390, y + 46, 1150, y + 46), fill="#d5dae3", width=1)
    y += 110
    for nom, v, gras in [("Sous-total HT", f["total_ht"], False), (f"TVA {f['taux_tva']} %", f["montant_tva"], False), ("À payer TTC", f["total_ttc"], True)]:
        t(760, y, nom, 27, gras)
        t(1150, y, montant(v), 27, gras, droite=True)
        y += 54
    t(390, 1620, "Document fictif, sans valeur commerciale", 18, couleur="#6b7280")
    return im


def dessiner_classique(f):
    """Noir et blanc, police Times, tableau quadrillé, totaux à gauche."""
    im, d, t = page()
    ecrire = lambda x, y, texte, taille, gras=False, droite=False: t(x, y, texte, taille, gras, "black", droite, "times")
    s, c = f["fournisseur"], f["client"]
    ecrire(90, 80, s["nom"], 44, True)
    ecrire(90, 138, f"{s['adresse']} - {s['ville']}", 26)
    d.line((90, 190, 1110, 190), fill="black", width=3)
    ecrire(90, 230, f"Facture n° {f['numero']} du {jour_court(f['date'])}", 34, True)
    ecrire(90, 285, f"Règlement : {f['mode_paiement']}, au plus tard le {jour_court(f['date_echeance'])}", 26)
    d.rectangle((600, 350, 1110, 500), outline="black", width=2)
    ecrire(620, 362, "Doit :", 22)
    ecrire(620, 392, c["nom"], 30, True)
    ecrire(620, 430, c["adresse"], 25)
    ecrire(620, 462, c["ville"], 25)
    y, h, bords = 570, 58, [90, 560, 700, 900, 1110]
    for i in range(len(f["lignes"]) + 1):
        for g, dr in zip(bords, bords[1:]):
            d.rectangle((g, y, dr, y + h), outline="black", width=2)
        if i == 0:
            valeurs, gras = ("Article", "Quantité", "Prix HT", "Montant HT"), True
        else:
            l = f["lignes"][i - 1]
            valeurs, gras = (l["designation"], l["quantite"], montant(l["prix_unitaire_ht"]), montant(l["montant_ht"])), False
        ecrire(102, y + 14, valeurs[0], 26, gras)
        for x, v in zip(bords[2:], valeurs[1:]):
            ecrire(x - 12, y + 14, v, 26, gras, droite=True)
        y += h
    y += 50
    for nom, v in [("Total hors taxes", f["total_ht"]), (f"TVA au taux de {f['taux_tva']} %", f["montant_tva"]), ("Net à payer", f["total_ttc"])]:
        ecrire(90, y, nom, 28, nom == "Net à payer")
        ecrire(620, y, f"{montant(v)} {f['devise']}", 28, nom == "Net à payer", droite=True)
        y += 50
    ecrire(90, 1620, "Document fictif, sans valeur commerciale", 20)
    return im


def en_photo(im, hasard):
    """Imite une photo de téléphone : feuille penchée, ombre, flou léger, bruit et compression."""
    angle = float(hasard.choice([-1, 1]) * hasard.uniform(1.5, 3.0))
    im = im.resize((1090, 1541), Image.LANCZOS).rotate(angle, expand=True, fillcolor="#8a7866", resample=Image.BICUBIC)
    fond = Image.new("RGB", (LARGEUR, HAUTEUR), "#8a7866")
    fond.paste(im, ((LARGEUR - im.width) // 2, (HAUTEUR - im.height) // 2))
    pixels = np.asarray(fond.filter(ImageFilter.GaussianBlur(1.1)), dtype=np.float32)
    ombre = np.linspace(1.0, 0.68, LARGEUR)[None, :, None]
    pixels = pixels * ombre + hasard.normal(0, 7, pixels.shape)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def creer():
    """Dessine les 12 factures, enregistre images et étiquettes, et renvoie la liste."""
    (NOUVELLES / "images").mkdir(parents=True, exist_ok=True)
    hasard = np.random.default_rng(SEED)
    images = [dessiner_meme_modele(f) for f in MEMES]
    images += [dessiner_moderne(f) for f in AUTRES[:2]] + [dessiner_classique(f) for f in AUTRES[2:]]
    cas = [("meme_modele", f, im) for f, im in zip(MEMES, images)]
    cas += [("autre_modele", f, im) for f, im in zip(AUTRES, images[4:])]
    # mêmes contenus que les originaux : la différence de score vient donc de la qualité de l'image
    cas += [("photo", *cas[i][1:2], en_photo(cas[i][2], hasard)) for i in (0, 3, 4, 7)]
    factures = []
    for i, (groupe, label, im) in enumerate(cas, 1):
        nom = f"{i:02d}_{groupe}.jpg"
        im.save(NOUVELLES / "images" / nom, quality=60 if groupe == "photo" else 92)
        factures.append({"image": f"../nouvelles/images/{nom}", "groupe": groupe, "label": label})
    lignes = [json.dumps(f, ensure_ascii=False) for f in factures]
    (NOUVELLES / "nouvelles.jsonl").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return factures
