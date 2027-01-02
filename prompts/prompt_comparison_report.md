# S5 — comparaison des trois stratégies de prompt (résultat provisoire)

## Protocole exécuté

- **Même lot de 30 questions** : 24 couvertes par les documents locaux, 6 hors corpus.
- **Même top 5 de passages** pour A, B et C sur chaque question, vérifié automatiquement.
- **Même modèle** : `Qwen/Qwen2.5-1.5B-Instruct`, poids locaux vérifiés par SHA-256 (`dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`), génération gloutonne, sans échantillonnage.
- A : instruction simple ; B : contraintes de sources et d'abstention ; C : exemples de format. Les instructions sont celles de `prompts/compare_prompts.py`, sans modification pendant l'expérience.
- Les 90 réponses brutes sont dans `prompt_results_transformers.jsonl`. Les empreintes de l'index et des questions sont dans `summary_transformers.json`.

## Mesures automatiques

| Stratégie | Questions couvertes répondues | Réponses couvertes avec citation d'un document retrouvé | Refus corrects hors corpus | Latence moyenne |
|---|---:|---:|---:|---:|
| A — instruction simple | 24/24 | **0/24** | 6/6 | 3,47 s |
| B — contraintes de sources | 19/24 | **5/24** | 6/6 | 1,91 s |
| C — exemples de format | 21/24 | **1/24** | 6/6 | 3,29 s |

Les trois prompts refusent bien les six questions hors corpus. **Aucun ne produit de citations suffisamment régulières** pour satisfaire F7. B est le plus performant *sur la présence de citations et la latence*, mais il refuse à tort cinq questions pourtant couvertes (C08, C10, C17, C19, C24). C refuse à tort C17, C19 et C23. A répond aux 24 questions couvertes, mais sans citation vérifiable.

## Exemples d'erreurs utiles pour décider

- **C01, école** : A et B ajoutent des explications sur le comportement des adultes qui ne correspondent pas clairement au passage attendu ; C reprend la raison documentée, à savoir qu'un enfant peut surgir ou traverser brusquement, mais omet la citation.
- **C08, voie de gauche** : B répond « Information non trouvée » alors que des passages sur les risques de cette occupation sont retrouvés. A et C donnent une réponse sur le sujet, sans citation.
- **C19, réaction à 90 km/h** : le corpus contient « environ 25 mètres » pour une seconde. A donne cette valeur ; B et C refusent malgré la source disponible.
- **C25, capitale du Japon** : les trois prompts refusent correctement une question hors corpus.

## Décision de travail

**B est le meilleur candidat relatif pour une nouvelle itération**, car il obtient le plus de réponses avec citation d'un document présent dans le contexte et la latence moyenne la plus faible. **Aucun des trois ne doit être retenu tel quel pour l'application** : le meilleur ne cite que 5/24 réponses couvertes et s'abstient à tort dans cinq cas. Il faut renforcer ou sécuriser l'ajout des citations et retester sur des questions nouvelles avant intégration.

Cette décision est **provisoire**. La fidélité et la pertinence ne sont pas déduites de la seule présence de `[DOC_ID]`. La feuille `review_90.csv` contient encore les colonnes de notation humaine vides ; l'avis indépendant de Chaymae reste nécessaire pour le choix final annoncé par le cahier des charges.
