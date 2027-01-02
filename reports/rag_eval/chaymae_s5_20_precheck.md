# Précontrôle automatique des 20 réponses RAG communes

Le fichier `relecture/precheck_20_FOR_REVIEW.csv` inspecte les réponses M01–M20 que Marwan et Chaymae doivent relire séparément.

- Le passage attendu exact est dans les cinq passages retrouvés pour **17/20** questions.
- Tous les identifiants des documents cités appartiennent à des documents retrouvés pour **20/20** réponses.
- **6/20** réponses comportent au moins une ligne commençant probablement au milieu d'une phrase : M01, M03, M09, M12, M15 et M16.

Ces contrôles ne mesurent pas la fidélité de la réponse ni sa pertinence. La feuille `relecture/review_20_chaymae.csv` conserve les colonnes d'avis vides pour la relecture personnelle de Chaymae. Après sa saisie, `relecture/summarize_review_20.py` calculera les taux.
