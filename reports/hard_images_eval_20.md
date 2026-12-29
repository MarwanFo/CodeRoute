# Évaluation du signalement de doute (F4) — 20 images difficiles

Seuils calibrés **exclusivement sur `val.csv` (percentile 2 %)** : ResNet18 (`prob ≥ 0.9289`, `énergie ≥ 4.76`) · CNN scratch (`prob ≥ 0.7813`, `énergie ≥ 3.65`).

| Modèle | Images signalées en doute | Objectif cahier des charges | Statut |
|---|---:|---:|---|
| **ResNet18 pré-entraîné** | **20 / 20** | ≥ 14 / 20 | ✅ Atteint |
| **CNN from scratch** | **16 / 20** | ≥ 14 / 20 | ✅ Atteint |

## Détail par catégorie (ResNet18)

| Catégorie | Signalées / Total |
|---|---:|
| `blurry` | 2 / 2 |
| `occluded` | 2 / 2 |
| `off_topic` | 6 / 6 |
| `unknown_sign` | 10 / 10 |
