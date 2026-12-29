# Expérience ciblée : panneaux piétons

## Diagnostic

Sur les cinq photos externes de la classe 27, le CNN initial classait 0/5 panneaux après recadrage. L'inspection visuelle a montré que ces photos portent un pictogramme de passage piéton avec bandes, alors que les images d'entraînement GTSRB 27 montrent surtout un piéton sans bandes. La validation GTSRB initiale était déjà à 100 % : elle ne mesurait pas ce décalage visuel.

## Protocole

- Le checkpoint initial `models/cnn_scratch_best.pt` a été conservé.
- Expérience 1 : cinq epochs de fine-tuning avec augmentation et suréchantillonnage de la classe 27, sur `data/splits/train.csv` uniquement.
- Expérience 2 : même procédure, avec huit recadrages indépendants de panneaux A13b sous CC BY-SA, répertoriés dans `data/augmentation/pedestrian_crossing/sources.csv`. Aucun des cinq exemples externes de piétons n'a été utilisé pour l'entraînement.
- Expérience 3 : mêmes huit recadrages, avec une perte de distillation qui maintient les sorties du CNN initial sur les images d'entraînement des neuf autres classes.
- Les checkpoints expérimentaux ont été choisis sur `data/splits/val.csv`, avec F1 macro à moins de 0,002 du modèle initial et rappel piétons non inférieur. L'évaluation externe a ensuite été exécutée sur les 50 photos existantes.

| Modèle | F1 macro GTSRB test (4 560) | Piétons externes recadrés | Travaux externes recadrés | Top-1 externe recadré (50) | F1 macro externe |
|---|---:|---:|---:|---:|---:|
| CNN initial | 0,9944 | 0/5 | 5/5 | 82 % | 0,7982 |
| Augmentation GTSRB seule | 0,9943 | 0/5 | 5/5 | 80 % | 0,7811 |
| Augmentation + 8 photos A13b | 0,9950 | 4/5 | 2/5 | 84 % | 0,8482 |
| Augmentation + 8 photos A13b + distillation | 0,9940 | 3/5 | 5/5 | 86 % | 0,8661 |

## Décision

Le deuxième candidat améliore nettement les cinq photos de piétons, mais régresse sur les travaux. La distillation garde les travaux à 5/5 et améliore le total à 86 %, avec 3/5 piétons et aucune erreur recadrée non signalée par le mécanisme de doute ; elle régresse toutefois de 4/5 à 3/5 sur « Sens interdit ». Ce troisième candidat est le plus équilibré des trois expériences, mais reste **expérimental** : le checkpoint CNN utilisé par l'application n'a pas été remplacé. Les cinq photos de piétons ont servi au diagnostic qui a motivé l'ajout de la variante A13b : leurs scores ne sont donc plus une estimation indépendante de généralisation pour ces candidats. Une nouvelle série de photos, distincte des sources d'entraînement et de ces 50 photos, est nécessaire avant de choisir un nouveau checkpoint pour l'application. Le ResNet18 existant reste le meilleur modèle global sur le jeu externe actuel (90 % après recadrage).

## Reproduire

```powershell
.venv\Scripts\python.exe scripts\finetune_cnn_pedestrians.py
.venv\Scripts\python.exe scripts\evaluate_cnn_pedestrian_candidate.py
.venv\Scripts\python.exe scripts\finetune_cnn_pedestrians.py --crossing-examples
.venv\Scripts\python.exe scripts\evaluate_cnn_pedestrian_candidate.py --crossing-examples
.venv\Scripts\python.exe scripts\finetune_cnn_pedestrians.py --crossing-examples --distill-other-classes
.venv\Scripts\python.exe scripts\evaluate_cnn_pedestrian_candidate.py --crossing-examples --distill-other-classes
```

Les mesures détaillées figurent dans les six fichiers JSON de `reports/` dont le nom commence par `cnn_pedestrian_`, `cnn_crossing_` ou `cnn_crossing_distilled_`. Les trois poids candidats sont sauvegardés séparément dans `models/` et ne sont pas inclus dans Git selon `.gitignore`.
