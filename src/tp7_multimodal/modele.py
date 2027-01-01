"""Modèle du TP7 : chargement de Qwen2.5-VL en 4 bits et prédiction sur une facture."""

import json
import os

# Windows n'a pas triton : on désactive les kernels du Hub (à faire avant d'importer transformers)
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from PIL import Image as PILImage
from tqdm.auto import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from tp7_multimodal.donnees import FACTURES, MODELE, QUESTION

MAX_TOKENS = 1024  # la plus longue facture du dataset tient largement dedans
PIXELS_MAX = 768 * 28 * 28  # au plus 768 tokens par image, comme le prof


def charger_processeur(source=MODELE):
    processeur = AutoProcessor.from_pretrained(source)
    processeur.image_processor.size["longest_edge"] = PIXELS_MAX
    return processeur


def charger_modele():
    """Modèle de langage en 4 bits (NF4) ; la partie vision reste en 16 bits pour bien lire l'image."""
    quantification = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODELE,
        quantization_config=quantification,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        use_kernels=False,
    )


def charger_modele_fine_tune(adaptateur):
    """Recharge le modèle de base en 4 bits, puis pose l'adaptateur LoRA enregistré par-dessus."""
    from peft import PeftModel

    return PeftModel.from_pretrained(charger_modele(), str(adaptateur)).eval()


@torch.inference_mode()
def predire_lot(modele, processeur, chemins):
    """Renvoie les textes bruts générés pour plusieurs images traitées ensemble (plus rapide)."""
    prompt = processeur.apply_chat_template(QUESTION, tokenize=False, add_generation_prompt=True)
    images = []
    for chemin in chemins:
        with PILImage.open(chemin) as im:
            images.append(im.convert("RGB"))
    entree = processeur(
        text=[prompt] * len(images), images=images, padding=True, padding_side="left", return_tensors="pt"
    ).to(modele.device)
    ids = modele.generate(**entree, max_new_tokens=MAX_TOKENS, do_sample=False, use_cache=True)
    reponses = ids[:, entree["input_ids"].shape[1]:]
    return [t.strip() for t in processeur.batch_decode(reponses, skip_special_tokens=True)]


def predire(modele, processeur, chemin):
    """Renvoie le texte brut généré pour une seule facture."""
    return predire_lot(modele, processeur, [chemin])[0]


def predire_tout(modele, processeur, factures, fichier=None, taille_lot=5):
    """Prédit toutes les factures par lots, puis enregistre les réponses brutes dans un fichier JSON."""
    modele.eval()
    predictions = []
    for i in tqdm(range(0, len(factures), taille_lot)):
        lot = factures[i : i + taille_lot]
        textes = predire_lot(modele, processeur, [FACTURES / f["image"] for f in lot])
        predictions += [{"image": f["image"], "attendu": f["label"], "texte": t} for f, t in zip(lot, textes)]
    if fichier:
        fichier.write_text(json.dumps(predictions, ensure_ascii=False, indent=1), encoding="utf-8")
    return predictions
