# TP7 · Fine-tuning multimodal de Qwen2.5-VL-3B (factures → JSON)

Adaptation du modèle vision-langage `Qwen/Qwen2.5-VL-3B-Instruct` par **QLoRA** pour lire l'image d'une facture et produire un document JSON structuré.

Cours « IA Générative Multi-Modale et Agentique », Pr. Mohamed Youssfi, ENSET Mohammedia.

## Progression

- [x] Étape 1 : environnement, GPU, exploration et préparation du dataset (notebook 01)
- [ ] Étape 2 : métriques et évaluation du modèle de base (notebook 02)
- [ ] Étape 3 : fine-tuning QLoRA avec SFTTrainer et courbes d'apprentissage (notebook 03)
- [ ] Étape 4 : évaluation après fine-tuning, comparaison, rechargement de l'adaptateur (notebook 04)
- [ ] Étape 5 : tests sur de nouvelles factures et analyse des erreurs (notebook 05)
- [ ] Étape 6 : compte rendu (fine-tuning, LoRA, QLoRA, quantification, distillation, IA agentique) et README final

## Structure

```
tp7-finetuning-multimodal/
├── data/factures/          dataset du prof (non versionné, 48 Mo)
├── docs/                   graphiques et compte rendu
├── notebooks/              un notebook exécuté par étape
├── resultats/              prédictions, scores, adaptateur LoRA
└── src/tp7_multimodal/     code commun aux notebooks
    └── donnees.py          chargement, prompt, format image + prompt + completion
```

## Installation (Windows, GPU NVIDIA)

```powershell
uv sync
```

`pyproject.toml` pointe vers le dépôt CUDA de PyTorch : `uv sync` installe donc directement la version GPU.

Décompresser ensuite `factures.zip` (fourni par le prof) dans `data/`, pour obtenir `data/factures/train.jsonl` et `data/factures/images/`.

Dans VS Code, ouvrir un notebook et choisir le kernel `.venv`.

## Dataset

| Partition | Factures |
|---|---|
| Entraînement | 240 |
| Validation | 30 |
| Test | 30 |

`facture_00184` est répétée trois fois dans `train.jsonl` (242 lignes) : les copies sont retirées au chargement. Il n'y a aucune image commune entre les partitions.

![Répartition du dataset](docs/dataset.png)

## Choix technique : QLoRA

Le GPU utilisé (RTX 3060 Laptop) a 6 Go de VRAM. Les poids du modèle en 16 bits occupent environ 7 Go, donc ils ne tiennent pas. Le modèle de base sera chargé en 4 bits (NF4) et seuls les adaptateurs LoRA seront entraînés.
