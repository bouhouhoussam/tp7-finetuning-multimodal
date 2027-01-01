# Compte rendu du TP7 : fine-tuning multimodal pour l'extraction de factures

Cours « IA Générative Multi-Modale et Agentique », Pr. Mohamed Youssfi, ENSET Mohammedia.

## 1. Résumé

Le but est de lire l'image d'une facture et de produire un JSON structuré. Le modèle `Qwen2.5-VL-3B-Instruct` a été adapté par **QLoRA** sur 240 factures, avec un GPU de 6 Go.

- Sur les 30 factures de test, les factures entièrement exactes passent de **66,7 % à 96,7 %**, et les réponses en JSON pur de **0 % à 100 %**.
- Sur 12 factures d'un autre type, le format reste parfait, mais seules **4 sur 12** sont exactes, comme avant le fine-tuning.

Le fine-tuning a donc très bien appris **le format et cette mise en page**, mais pas à mieux lire n'importe quelle facture.

## 2. Concepts fondamentaux

### Les trois façons d'entraîner un modèle existant

| Technique | Données | But |
|---|---|---|
| Pré-entraînement continu | Textes bruts d'un domaine | Ajouter des connaissances |
| SFT (fine-tuning supervisé) | Paires question et bonne réponse | Apprendre une tâche précise : **c'est le cas ici** |
| Préférences et renforcement | Réponses comparées ou notées | Rendre les réponses préférables pour l'humain |

Dans la troisième famille, **RLHF** entraîne un modèle de récompense à partir d'avis humains, puis optimise le LLM avec un algorithme de renforcement comme **PPO**. **DPO** apprend directement à partir de paires « réponse préférée / réponse rejetée », sans modèle de récompense, ce qui est plus simple.

### Full fine-tuning, PEFT, LoRA et QLoRA

- **Full fine-tuning** : tous les poids sont modifiés. Il faut garder en mémoire les poids, leurs gradients et les états de l'optimiseur : impossible ici avec 6 Go.
- **PEFT** : famille de méthodes qui n'entraînent qu'une petite partie des paramètres.
- **LoRA** : les poids `W` sont gelés. On apprend une correction formée de deux petites matrices :

  `W' = W + (alpha / r) × B × A`

  Avec `r = 8` sur `q_proj` et `v_proj`, cela fait **1 843 200** paramètres entraînés sur 3,76 milliards, soit 0,05 %.
- **QLoRA** : LoRA, avec en plus le modèle de base **quantifié en 4 bits (NF4)**. NF4 place ses 16 valeurs possibles selon une loi normale, car les poids d'un réseau suivent à peu près cette répartition.

| Précision des poids | Mémoire des poids (calcul théorique) |
|---|---|
| 32 bits | 14,0 Go |
| 16 bits | 7,0 Go |
| 4 bits | 1,7 Go |

En pratique, le modèle chargé occupe 2,25 Go, car la partie vision reste en 16 bits pour bien lire les images.

## 3. Méthode

**Données.** 240 factures d'entraînement, 30 de validation, 30 de test, sans image commune. Une facture répétée trois fois dans `train.jsonl` a été dédoublonnée.

**Format d'un exemple.** `image` (la facture), `prompt` (les consignes du prof, mot pour mot) et `completion` (le JSON attendu). La loss ne porte que sur la completion.

**Rôle des hyperparamètres**

| Hyperparamètre | Valeur | Rôle |
|---|---|---|
| `r` | 8 | Taille des matrices A et B. Plus grand : plus de capacité, mais plus de mémoire et de risque de surapprentissage |
| `lora_alpha` | 16 | Force de la correction (`alpha / r = 2`) |
| `lora_dropout` | 0,05 | Coupe 5 % des entrées au hasard, contre le surapprentissage |
| `target_modules` | `q_proj`, `v_proj` | Couches d'attention qui reçoivent LoRA |
| `learning_rate` | 1e-4 | Taille des pas. Trop grand : instable. Trop petit : lent |
| `warmup_steps` | 5 % | Montée progressive du learning rate pour un départ stable |
| `num_train_epochs` | 2 | Nombre de passages sur les données |
| Batch × accumulation | 1 × 4 | Batch effectif de 4 avec la mémoire d'une seule facture |
| `gradient_checkpointing` | oui | Recalcule des activations pour économiser la VRAM, au prix d'un peu de temps |
| `bf16` | oui | Calculs en 16 bits, plus rapides et moins gourmands |

**Métriques.** JSON strict (la réponse entière est du JSON), champs exacts, factures exactes, numéro, total TTC et lignes exactes. Les écritures équivalentes, comme `06/08/2025` et `2025-08-06`, sont acceptées. Une réponse illisible compte pour 0.

## 4. Résultats

### Courbes d'apprentissage

![Courbes d'apprentissage](courbes_loss.png)

![Tableau de bord](historique.png)

- La **training loss** passe de 0,068 à 0,0016, surtout pendant la première époque.
- La **validation loss** baisse à chaque mesure, de 0,0706 à 0,0020, et reste proche de la training loss : aucun signe de surapprentissage. Le meilleur checkpoint est le dernier (pas 120).
- Le **learning rate** monte pendant l'échauffement, puis descend vers 0.
- La **gradient norm** diminue sans pic : l'entraînement est stable.

L'entraînement a duré environ 35 minutes, avec un pic de 4,9 Go de VRAM.

### Avant et après, sur les 30 factures de test

| Métrique | Avant (%) | Après (%) | Gain (points) | Prof, avant → après (%) |
|---|---|---|---|---|
| JSON strict | 0,00 | 100,00 | +100,00 | 100 → 100 (*) |
| Champs exacts | 98,63 | 99,92 | +1,30 | 98,47 → 99,75 |
| Facture exacte | 66,67 | 96,67 | +30,00 | 63,33 → 93,33 |
| Numéro exact | 100,00 | 100,00 | 0,00 | 100 → 100 |
| TTC exact | 100,00 | 100,00 | 0,00 | 100 → 100 |
| Lignes exactes | 73,33 | 96,67 | +23,33 | 73,33 → 93,33 |

(*) Le prof extrait le JSON du texte avant de mesurer. Ici, les balises Markdown autour du JSON comptent comme une erreur.

![Comparaison avant et après](comparaison.png)

Avant le fine-tuning, le modèle lisait déjà bien, mais il désobéissait aux consignes : balises Markdown dans les 30 réponses, dates au mauvais format, noms mis en majuscules. Ces défauts ont disparu. Les résultats en 4 bits sont proches de ceux du prof en 16 bits : la quantification n'a pas dégradé visiblement la tâche.

### Sur 12 nouvelles factures

![Nouvelles factures](nouvelles_factures.png)

| Groupe | Champs exacts, base (%) | Champs exacts, fine-tuné (%) | Factures exactes, fine-tuné |
|---|---|---|---|
| Même mise en page | 98,3 | 99,4 | 3 sur 4 |
| Autre mise en page | 87,6 | 92,2 | 1 sur 4 |
| Imitation de photo | 76,9 | 85,5 | 0 sur 4 |
| Ensemble | 87,6 | 92,4 | 4 sur 12 |

Ces scores ne comptent pas la différence entre `'` et `’`.

**Exemple réussi** (mise en page jamais vue) : `{"numero": "2027/0417", "date": "2027-01-15", "mode_paiement": "Carte bancaire", "devise": "EUR", ..., "total_ttc": 2053.37}`. La date était écrite « 15 janvier 2027 » sur l'image.

**Erreurs observées**

| Erreur | Exemple | Cause probable |
|---|---|---|
| Chiffre des milliers oublié | `4 380,75` lu `380.75` | L'espace sépare le premier chiffre du reste |
| Fournisseur et client confondus | Nom du client mis dans `fournisseur` | Le mot « Fournisseur » n'est pas écrit sur la facture |
| Ville collée à l'adresse | `18, rue du Phare Essaouira` | Mise en page différente ou image penchée |

## 5. Difficultés rencontrées

- **6 Go de VRAM** : le modèle en 16 bits ne tient pas, d'où le choix de QLoRA.
- **Débordement de mémoire** : en alternant entraînement et validation, la mémoire réservée montait à 6,6 Go. Un plafond et un vidage régulier du cache l'ont ramenée à 4,9 Go.
- **Windows sans `triton`** : il a fallu désactiver les kernels du Hub.
- **Redémarrage du PC** pendant l'entraînement : reprise à la sauvegarde du pas 100, sans perte.
- **Vitesse** : environ 25 s par facture en 4 bits. Traiter les factures par lots divise ce temps par trois environ.

## 6. Améliorations

**Testées**
- **Contrôle des calculs** (quantité × prix, somme des lignes, TVA, TTC) : il signale 6 des 8 nouvelles factures fausses et la seule erreur du test, sans fausse alerte. Il ne voit pas les erreurs de noms.
- **Résolution doublée sans réentraîner** : pas de gain global (4 → 3 factures exactes sur 12).

**Proposées**
1. Entraîner avec plusieurs mises en page, devises et taux de TVA, et avec des photos dégradées. C'est la priorité.
2. Ajouter des exemples où le fournisseur et le client ne sont pas nommés comme tels.
3. Réentraîner à une résolution plus élevée, puis comparer.
4. Faire relire par un humain les factures signalées par le contrôle.

**Limites de l'étude** : 30 et 12 factures sont de petits échantillons, toutes les factures sont fictives, et un seul entraînement a été réalisé.

## 7. Distillation de connaissances

Un grand modèle **professeur** (par exemple 72B) transmet ses capacités à un petit modèle **élève** (par exemple 3B), moins cher et plus rapide à utiliser.

| Type | Ce que l'élève imite | Avantage | Contrainte |
|---|---|---|---|
| Par les réponses (*hard*) | Les textes générés par le professeur | Simple : c'est un SFT sur des réponses générées | Perd les nuances du professeur |
| Par les probabilités (*soft*) | La distribution des prochains tokens (divergence KL) | Plus riche : montre aussi les hésitations | Accès aux probabilités et vocabulaires compatibles |
| Par les représentations (*feature*) | Les couches internes du professeur | Transfert plus profond | Accès à l'intérieur du modèle et couches à faire correspondre |

**Application à ce TP** : un modèle Qwen2.5-VL de 72B pourrait étiqueter des milliers de factures variées. Après contrôle des calculs, ces réponses serviraient à entraîner le 3B. Cela répondrait au manque de variété constaté plus haut.

## 8. Comparaison des techniques

| Technique | Objectif | Ce qui change | Résultat |
|---|---|---|---|
| Fine-tuning | Spécialiser un modèle sur une tâche | Tout ou partie des poids | Même taille, plus compétent sur la tâche |
| LoRA | Entraîner moins de paramètres | Petites matrices A et B ajoutées, base gelée | Un adaptateur de quelques Mo |
| QLoRA | Réduire la mémoire du fine-tuning | LoRA sur une base en 4 bits | Entraînement possible sur un petit GPU |
| Quantification | Réduire la mémoire du modèle | La précision des nombres, sans apprentissage en général | Modèle plus léger, parfois un peu moins précis |
| Distillation | Transférer un grand modèle vers un petit | Les poids de l'élève | Un nouveau modèle plus compact |

Ces techniques se combinent : ce TP utilise à la fois fine-tuning, LoRA et quantification.

## 9. Intégration dans une IA agentique

Le modèle peut devenir un **outil** d'un agent, par exemple exposé par un serveur MCP comme dans le projet MaintiDoc :

```
Image → outil d'extraction (modèle fine-tuné) → contrôle des calculs
      → correct : résumé proposé → validation humaine → enregistrement
      → douteux : relecture humaine obligatoire
```

- **RAG multimodal** : les JSON extraits sont indexés avec les images, pour répondre à « quelles factures de ce fournisseur arrivent à échéance ce mois-ci ? ».
- **Diagnostic d'équipements** : la même méthode s'applique à des photos de pannes ou à des captures d'écran de codes d'erreur. Il faudrait un dataset de photos annotées (équipement, symptôme, code d'erreur), et garder l'approbation humaine avant de créer un ticket.

## 10. Conclusion

QLoRA permet d'adapter un modèle vision-langage de 3,76 milliards de paramètres sur un ordinateur portable en 35 minutes, avec un adaptateur de 7,4 Mo. Le gain est net sur la tâche apprise. Le test sur d'autres factures montre toutefois qu'un bon score sur un test trop semblable à l'entraînement ne suffit pas : la variété des données compte autant que la technique.
