# Comparaison des modèles de vision — GTSRB (10 classes, C3)

Évaluation réalisée sur le **même jeu de test principal** (`data/splits/test.csv`, 4 560 images, 0 piste partagée, 0 doublon exact).

| Critère | CNN from scratch (Marwan) | ResNet18 pré-entraîné (Chaymae) |
|---|---:|---:|
| Objectif cahier des charges | F1 macro ≥ 0,90 | F1 macro ≥ 0,95 |
| **Test F1 macro** | **0.9944** | **0.9971** |
| Test Accuracy | 99.61 % | 99.87 % |
| Erreurs totales (/ 4 560) | 18 | 6 |
| Confusions limites `30 / 50 / 80` | 9 | 3 |
| Meilleur F1 validation | 1.0000 | 1.0000 |
| Résolution d'entrée | 64×64 | 128×128 |
| Paramètres entraînables | 1,207,402 | 11,181,642 |
| Taille du fichier `.pt` | 4.63 Mo | 42.73 Mo |
| Durée d'entraînement (GPU) | 466.8 s | 533.0 s |
| Latence moyenne / image | 1.20 ms | 2.59 ms |

## F1 par classe (jeu de test)

| Classe | CNN from scratch | ResNet18 pré-entraîné |
|---|---:|---:|
| Limitation à 30 km/h | 0.9959 | 0.9986 |
| Limitation à 50 km/h | 0.9947 | 0.9980 |
| Limitation à 80 km/h | 0.9944 | 0.9992 |
| Dépassement interdit | 1.0000 | 1.0000 |
| Cédez le passage | 0.9986 | 0.9993 |
| Stop | 1.0000 | 1.0000 |
| Sens interdit | 1.0000 | 1.0000 |
| Travaux | 0.9927 | 0.9979 |
| Piétons (danger) | 1.0000 | 0.9836 |
| Sens giratoire obligatoire | 0.9677 | 0.9945 |

## Synthèse
- Les deux modèles dépassent largement les objectifs fixés (`0.90` et `0.95`).
- **ResNet18 pré-entraîné** atteint **`0.9971`** de F1 macro et divise par **3** le nombre total d'erreurs (18 → 6) ainsi que les confusions `30 / 50 / 80` (9 → 3).
- **CNN from scratch** reste ~9× plus léger (`4.63` Mo vs `42.73` Mo) tout en offrant `0.9944` de F1 macro.
