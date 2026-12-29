# Évaluation externe — 50 photos (Maroc & licence libre)

Évaluation réalisée sur les **50 photos externes brutes (scènes complètes non recadrées)** afin de mesurer l'écart de généralisation entre GTSRB (Allemagne, panneaux recadrés) et des scènes réelles extérieures.

| Modèle | Top-1 Accuracy (brut) | Top-3 Accuracy (brut) | F1 macro (brut) | Doute signalé (demande recadrage F4) |
|---|---:|---:|---:|---:|
| ResNet18 pré-entraîné | 12.0 % | 38.0 % | 0.0978 | 50 / 50 |
| CNN from scratch | 8.0 % | 24.0 % | 0.0483 | 35 / 50 |

## Analyse de l'écart (GTSRB → scènes réelles)
- Sur GTSRB, les modèles reçoivent des vignettes ROI serrées (`F1 = 0.9971` / `0.9944`). Sur des photos de rue complètes non recadrées, le panneau n'occupe souvent que 5 à 25 % de l'image, entouré d'arbres, véhicules et façades.
- Le détecteur **F4** signale majoritairement un doute sur ces scènes trop larges et invite le candidat à **recadrer plus serré** (F1), ce qui restaure la reconnaissance (ex. `stop_01_agadir.jpg` : `37.3 %` brut → `89.8 % Stop` après recadrage).
- S'y ajoute le décalage de domaine : panneaux Stop marocains en arabe (`قف`), panneaux travaux temporaires jaunes vs blancs, angles et éclairages variés.
