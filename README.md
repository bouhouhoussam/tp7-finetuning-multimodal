# TP7 · Fine-tuning multimodal de Qwen2.5-VL-3B (factures → JSON)

Adaptation du modèle vision-langage `Qwen/Qwen2.5-VL-3B-Instruct` par **QLoRA** pour lire l'image d'une facture et produire un document JSON structuré.

Cours « IA Générative Multi-Modale et Agentique », Pr. Mohamed Youssfi, ENSET Mohammedia.

## Progression

- [x] Étape 1 : environnement, GPU, exploration et préparation du dataset (notebook 01)
- [x] Étape 2 : métriques et évaluation du modèle de base (notebook 02)
- [x] Étape 3 : fine-tuning QLoRA avec SFTTrainer et courbes d'apprentissage (notebook 03)
- [x] Étape 4 : évaluation après fine-tuning, comparaison, rechargement de l'adaptateur (notebook 04)
- [x] Étape 5 : tests sur de nouvelles factures et analyse des erreurs (notebook 05)
- [ ] Étape 6 : compte rendu (fine-tuning, LoRA, QLoRA, quantification, distillation, IA agentique) et README final

## Structure

```
tp7-finetuning-multimodal/
├── data/factures/          dataset du prof (non versionné, 48 Mo)
├── data/nouvelles/         12 factures fictives créées pour l'étape 5
├── docs/                   graphiques et compte rendu
├── notebooks/              un notebook exécuté par étape
├── resultats/              prédictions, scores, adaptateur LoRA
└── src/tp7_multimodal/     code commun aux notebooks
    ├── donnees.py          chargement, prompt, format image + prompt + completion
    ├── modele.py           modèle en 4 bits, processeur, prédiction par lots
    ├── metriques.py        lecture du JSON, scores, liste des erreurs, contrôle des calculs
    └── nouvelles_factures.py   création des 12 nouvelles factures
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

Le GPU utilisé (RTX 3060 Laptop) a 6 Go de VRAM. Les poids du modèle en 16 bits occupent environ 7 Go, donc ils ne tiennent pas. Le modèle de langage est donc chargé en 4 bits (NF4), la partie vision reste en 16 bits, et seuls les adaptateurs LoRA seront entraînés. Une fois chargé, le modèle occupe 2,25 Go.

## Résultats avant fine-tuning

Mesurés sur les 30 factures de test, avec le prompt du prof (notebook 02).

| Métrique | Modèle de base (%) |
|---|---|
| JSON strict | 0,00 |
| Champs exacts | 98,63 |
| Facture exacte | 66,67 |
| Numéro exact | 100,00 |
| TTC exact | 100,00 |
| Lignes exactes | 73,33 |

![Scores avant fine-tuning](docs/scores_base.png)

- « JSON strict » vaut 0 % car toutes les réponses sont entourées de balises Markdown, malgré la consigne.
- Les autres scores acceptent les écritures équivalentes (`06/08/2025` pour `2025-08-06`). Sans cette tolérance, aucune facture n'est exacte.
- Sur 15 champs faux, 13 viennent d'une apostrophe ou des majuscules, et 2 sont de vraies erreurs de lecture.

## Fine-tuning

| Réglage | Valeur |
|---|---|
| Méthode | QLoRA : base en 4 bits gelée, LoRA `r=8`, `alpha=16`, dropout 0,05 |
| Modules ciblés | `q_proj`, `v_proj` |
| Paramètres entraînés | 1 843 200 sur 3,76 milliards (0,05 %) |
| Époques / learning rate | 2 / 1e-4 |
| Batch effectif | 4 (1 facture × 4 accumulations) |
| Durée / pic de VRAM | environ 35 min / 4,9 Go |
| Poids de l'adaptateur | 7,4 Mo |

La validation loss passe de 0,0706 à 0,0020. Le meilleur checkpoint est le dernier (pas 120), sans signe de surapprentissage.

![Courbes d'apprentissage](docs/courbes_loss.png)

![Training loss, validation loss, learning rate et gradient norm](docs/historique.png)

## Résultats : avant et après fine-tuning

Mêmes 30 factures de test, même prompt, mêmes métriques (notebook 04).

| Métrique | Avant (%) | Après (%) | Gain (points) |
|---|---|---|---|
| JSON strict | 0,00 | 100,00 | +100,00 |
| Champs exacts | 98,63 | 99,92 | +1,30 |
| Facture exacte | 66,67 | 96,67 | +30,00 |
| Numéro exact | 100,00 | 100,00 | 0,00 |
| TTC exact | 100,00 | 100,00 | 0,00 |
| Lignes exactes | 73,33 | 96,67 | +23,33 |

Si l'on exige le format demandé à la lettre (dates, nombres), les factures exactes passent de 0 à 29 sur 30.

![Comparaison avant et après](docs/comparaison.png)

La seule erreur restante est un chiffre oublié : `138.5` au lieu de `1138.5`. Un contrôle « quantité × prix unitaire = montant » la détecterait.

## Tests sur de nouvelles factures

12 factures fictives jamais vues, 4 par groupe (notebook 05). Les scores ne comptent pas la différence entre `'` et `’`.

![Exemples de nouvelles factures](docs/nouvelles_factures.png)

| Groupe | Champs exacts, base (%) | Champs exacts, fine-tuné (%) | Factures exactes, fine-tuné |
|---|---|---|---|
| Même mise en page | 98,3 | 99,4 | 3 sur 4 |
| Autre mise en page | 87,6 | 92,2 | 1 sur 4 |
| Imitation de photo | 76,9 | 85,5 | 0 sur 4 |
| Ensemble | 87,6 | 92,4 | 4 sur 12 |

- **Le format est acquis partout** : 12 réponses sur 12 sont du JSON pur, contre 0 pour le modèle de base.
- **La lecture ne se généralise pas** : 4 factures exactes sur 12, avant comme après le fine-tuning.
- **Erreurs principales** : chiffre des milliers oublié, fournisseur et client confondus, ville collée à l'adresse.
- **Contrôle des calculs** : il signale 6 des 8 factures fausses, sans fausse alerte.
- **Résolution doublée sans réentraîner** : pas de gain global.
- **Piste prioritaire** : entraîner avec des mises en page plus variées et des images dégradées.
