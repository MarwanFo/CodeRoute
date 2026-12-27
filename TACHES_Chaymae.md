# CodeRoute — feuille de route de Chaymar

Objectif commun de 50 % de l’effort par personne. À la fin de chaque semaine, comparer le temps passé et réattribuer une tâche si nécessaire. [Feuille de route de l’autre membre](TACHES_MARWAN.md).

## Mes tâches sur huit semaines

- [ ] **S1 — Cadrage.** Vérifier la correspondance GTSRB pour mes cinq classes (Limite 50, Limite 80, Dépassement interdit, Piétons et Sens giratoire). Réunir 25 photos marocaines, cinq par classe, prises à pied avec plaques et visages masqués, et 10 images difficiles supplémentaires. Compléter la note de cadrage pour obtenir deux pages au total.
- [ ] **S2 — Entraînement.** Préparer le découpage commun par séquence, vérifier les doublons et transmettre le découpage à Marwan. Entraîner le modèle pré-entraîné en PyTorch et livrer le notebook exécuté.
- [ ] **S3 — Vision et interface.** Afficher Grad-CAM et demander un nouveau cadrage sous le seuil de confiance (F3–F4). Régler le seuil sur la validation puis évaluer les 50 photos marocaines et les 20 images difficiles.
- [ ] **S4 — Recherche documentaire.** Inventorier 10 autres documents. Générer les réponses avec document, date et page ou section, et gérer les questions hors corpus (F7–F8). Préparer ensemble la démo de cinq minutes montrant la vision et le premier RAG.
- [ ] **S5 — Évaluation.** Comparer trois stratégies de prompt sur les mêmes 30 questions et justifier le choix. Préparer aussi mes 200 messages d’extraction (150 entraînement, 25 validation, 25 test écrits et annotés à la main). Relire les mêmes 20 réponses RAG que mon binôme.
- [ ] **S6 — Extraction et quiz.** Créer l’outil de quiz et l’historique SQLite supprimable. Adapter la prochaine question à une erreur récente (F14) et tester la progression. Écrire 50 questions de quiz avec réponse, explication et source, puis relire les 50 de l’autre membre.
- [ ] **S7 — Intégration.** Gérer les pannes d’outil et le refus au volant (F12–F13). Ajouter l’écran de progression et le bilan PDF avec score, thèmes, erreurs expliquées et sources (F15).
- [ ] **S8 — Livraison.** Tester le doute sur une photo floue, la panne d’historique, la poursuite du quiz et les refus de demandes au volant ou d’avis juridique. Exécuter mes 10 scénarios agent sur les 20 prévus, fournir au moins quatre tests automatisés, revoir les corrections de mon binôme et rédiger ma moitié du rapport. Préparer ensemble la vidéo de trois minutes et expliquer une partie réalisée par l’autre membre.

## Travailler directement sur main

1. Avant chaque séance, lancer `git pull --rebase origin main` et annoncer les fichiers que je vais modifier.
2. Se mettre d’accord sur la personne qui édite chaque fichier partagé pendant la séance.
3. Tester ma tâche, ajouter les fichiers concernés avec `git add`, puis créer un petit commit.
4. Lancer `git pull --rebase origin main`, résoudre les conflits ensemble si nécessaire, vérifier les tests et lancer `git push origin main`. Éviter le push forcé.

## Mes cinq panneaux GTSRB

| Panneau | ID GTSRB | Image de référence |
|---|---:|---|
| Limitation à 50 km/h | 2 | ![Limitation à 50 km/h](https://raw.githubusercontent.com/MounibLex/Computer-Vision-GTSRB/main/Meta/2.png) |
| Limitation à 80 km/h | 5 | ![Limitation à 80 km/h](https://raw.githubusercontent.com/MounibLex/Computer-Vision-GTSRB/main/Meta/5.png) |
| Dépassement interdit | 9 | ![Dépassement interdit](https://raw.githubusercontent.com/MounibLex/Computer-Vision-GTSRB/main/Meta/9.png) |
| Piétons (danger) | 27 | ![Piétons (danger)](https://raw.githubusercontent.com/MounibLex/Computer-Vision-GTSRB/main/Meta/27.png) |
| Sens giratoire obligatoire | 40 | ![Sens giratoire obligatoire](https://raw.githubusercontent.com/MounibLex/Computer-Vision-GTSRB/main/Meta/40.png) |

Source : [Table des classes et illustrations GTSRB](https://github.com/MounibLex/Computer-Vision-GTSRB#class-list-with-meta-images).
