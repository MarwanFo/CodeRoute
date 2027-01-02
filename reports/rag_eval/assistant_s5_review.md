# S5 — prérelecture indépendante de l'assistant

Cette évaluation porte sur les sorties **figées** déjà produites sur le PC de Marwan. Les notes sont celles de l'assistant, pas de Chaymae. Les colonnes `note_chaymae` et les scores des feuilles originales restent vides. Aucun entraînement, commit ou push n'a été effectué pour cette relecture.

## Comparaison de 90 réponses, 30 questions × 3 prompts

Fichiers : `prompts/review_90_assistant.csv` (notes ligne par ligne), `prompts/review_90.csv` (feuille de Chaymae inchangée). La fidélité vaut 1 si les affirmations substantielles sont appuyées par le corpus retrouvé. La pertinence vaut 1 si la réponse traite la question posée. Une abstention sur une question couverte vaut 0 pour les deux ; un refus correct hors corpus vaut 1 pour les deux. Ces jugements restent sujets à la validation de Chaymae.

| Prompt | Fidélité, 24 questions couvertes | Pertinence, 24 questions couvertes | Refus corrects, 6 hors corpus | Citations de document retrouvé, 24 couvertes |
|---|---:|---:|---:|---:|
| A — instruction simple | 14/24 | 22/24 | 6/6 | 0/24 |
| B — contraintes de sources | 15/24 | 14/24 | 6/6 | 5/24 |
| C — exemples | 13/24 | 19/24 | 6/6 | 1/24 |

Exemples à vérifier en priorité : C12-B recommande la marche arrière sur chaussée mouillée ; C14-B oublie l'arrêt complet au STOP ; C23-A donne 1 m en ville **et** hors agglomération, alors que le document indique 1 m et 1,5 m respectivement ; B refuse à tort C08, C10, C17, C19 et C24. **Aucun des trois prompts n'est prêt à être branché à l'application.** B reste le meilleur candidat relatif pour une nouvelle itération sur les citations, mais son taux de réponse est insuffisant.

## Relecture des 20 réponses RAG communes

Fichiers : `relecture/review_20_assistant.csv` (notes ligne par ligne), `relecture/review_20_chaymae.csv` (feuille de Chaymae inchangée). Les 20 réponses communes ont été générées **avant** la correction récente de l'extraction des phrases dans l'application.

- Pertinence par rapport à la question complète : **13/20**.
- Fidélité avec intégrité des phrases : **11/20**. Neuf réponses contiennent au moins un fragment qui commence ou finit au milieu d'un mot ou d'une phrase ; les notes correspondantes sont dans le CSV.
- Correspondance verbatim du texte et des métadonnées de citation avec les passages indexés : **60/60 lignes**. Cette vérification garantit la provenance des extraits, pas leur pertinence ni leur lisibilité.

La correction récente du générateur évite de reprendre ces fragments dans les **nouvelles** réponses. Elle ne modifie pas les 20 sorties figées de cet exercice de comparaison.

## 25 messages de test F5

`finetune/test_25_assistant_draft.jsonl` contient déjà 25 **brouillons rédigés par l'assistant**. Ils peuvent servir d'exemples de départ. `finetune/test_25_MANUAL_TO_FILL.csv` demeure vide, car le cahier des charges attend des messages écrits et vérifiés manuellement par Chaymae. Les brouillons ne doivent pas être présentés comme ses propres messages.

## Résultat exploitable et suite

`scripts/summarize_s5_ai_review.py` a vérifié les 90 notes, les 20 notes et le schéma des 25 exemples, puis produit `reports/rag_eval/s5_ai_review_summary.json`. Ces résultats permettent de poursuivre l'analyse technique sans attendre une deuxième relecture. Les feuilles au nom de Chaymae restent disponibles si elle souhaite ajouter son avis séparément.

Pour la suite de F5, les 25 exemples du fichier `finetune/test_25_assistant_draft.jsonl` peuvent servir de jeu d'essai **assisté par IA**. Garder ce nom et cette provenance dans les résultats. La prochaine itération doit surtout améliorer les citations et les refus à tort avant d'intégrer un prompt génératif à l'application.
