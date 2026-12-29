# Évaluation externe appariée : scène entière et panneau recadré

Les mêmes 50 images et les mêmes poids sont évalués deux fois. Les cadres de `data/external_rois.csv` ont été annotés visuellement, avant l'inférence ; ils simulent le recadrage manuel demandé dans l'application. Ce protocole ne mesure pas une détection automatique de panneau.

| Modèle | Top-1 brut | Top-1 recadré | Top-3 brut | Top-3 recadré | F1 macro brut | F1 macro recadré | Doutes brut / recadré |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet18 | 12.0% | 90.0% | 38.0% | 98.0% | 0.0978 | 0.8974 | 50 / 24 |
| CNN from scratch | 8.0% | 82.0% | 24.0% | 96.0% | 0.0483 | 0.7982 | 35 / 16 |

## Résultat par classe (correctes / 5)

| Classe | ResNet18 brut → recadré | CNN brut → recadré |
|---|---:|---:|
| Limitation à 30 km/h | 0 → 5 | 0 → 5 |
| Limitation à 50 km/h | 0 → 5 | 0 → 5 |
| Limitation à 80 km/h | 2 → 5 | 0 → 4 |
| Dépassement interdit | 0 → 4 | 0 → 4 |
| Cédez le passage | 1 → 5 | 0 → 5 |
| Stop | 1 → 5 | 1 → 5 |
| Sens interdit | 0 → 5 | 0 → 4 |
| Travaux | 1 → 3 | 0 → 5 |
| Piétons (danger) | 0 → 3 | 0 → 0 |
| Sens giratoire obligatoire | 1 → 5 | 3 → 4 |

## Sous-groupes

| Groupe | Images | ResNet18 brut → recadré | CNN brut → recadré |
|---|---:|---:|---:|
| Marwan | 25 | 12.0% → 92.0% | 4.0% → 96.0% |
| Chaymae | 25 | 12.0% → 88.0% | 12.0% → 68.0% |
| Photos marocaines documentées | 8 | 25.0% → 87.5% | 12.5% → 75.0% |
| Photos de remplacement | 42 | 9.5% → 90.5% | 7.1% → 83.3% |

## Limites du protocole

- Les 50 images mêlent photos prises au Maroc et photos étrangères sous licence libre ; elles ne constituent pas un test de 50 panneaux marocains.
- L'annotation utilise la connaissance de la position du panneau. Aucune image de test n'a servi à entraîner les modèles ou à régler le seuil de doute.
- Un recadrage peut améliorer la classification sans garantir que le score de confiance soit calibré sur des scènes réelles.
- Après recadrage, ResNet18 garde 0 erreur(s) non signalée(s) par F4 ; le CNN en garde 3. Le CNN échoue sur les 5 panneaux « Piétons (danger) » de ce jeu externe.
- Les images et le manifeste ROI doivent être revus si les sources sont remplacées ; le script bloque une image dont le SHA-256 ou les dimensions ont changé.
