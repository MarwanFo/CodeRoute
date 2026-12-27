# Note de cadrage — Projet 8 : CodeRoute (Partie 1 — Marwan)

> *Première moitié (~1 page) rédigée par Marwan. À fusionner avec la seconde moitié de Chaymae (`docs/note_de_cadrage_chaymae.md`) pour former la note de cadrage finale de 2 pages.*

## 1. Contexte et objectif

De nombreux candidats au permis de conduire au Maroc mémorisent visuellement les panneaux sans relier leur forme à la règle officielle ni au contexte de conduite (agglomération, hors agglomération, intersection, travaux). **CodeRoute** est un tuteur pédagogique intelligent qui combine **vision par ordinateur**, **recherche documentaire sourcée (RAG)**, **extraction structurée par LLM affiné** et **orchestration agentique** afin de :

1. Reconnaître 10 panneaux essentiels à partir d'une photo recadrée et expliquer la prédiction (Grad-CAM + signalement de doute).
2. Expliquer les règles applicables en s'appuyant sur le **Code de la route marocain (Loi n° 52-05)** et les documents publics de la **NARSA**, avec citation systématique de la source, de sa date et de la section/page.
3. Proposer des révisions adaptatives (banque de 100 questions, suivi de progression, bilan PDF) et permettre à un moniteur de consulter les journaux et corriger les questions.

## 2. Périmètre et règles de prudence

- **Utilisateurs cibles** : candidat au permis de conduire et moniteur d'auto-école (comptes fictifs uniquement, historique supprimable — C12).
- **Langue** : français obligatoire (darija en option uniquement après validation des 16 fonctions F1–F16).
- **Hors périmètre** : assistance pendant la conduite (refus explicite avec consigne de sécurité — F13), contestation d'amende, avis juridique, conduite autonome, entraînement d'un LLM from scratch.
- **Priorité réglementaire** : en cas de différence entre le corpus allemand (GTSRB) et la réglementation locale, la règle marocaine prévaut systématiquement.

## 3. Choix des 10 panneaux (GTSRB) et répartition initiale

| Indice | ID GTSRB | Panneau (FR) | Responsable (photos Maroc & S1) |
|---:|---:|---|---|
| 0 | 1 | Limitation à 30 km/h | Marwan |
| 1 | 2 | Limitation à 50 km/h | Chaymae |
| 2 | 5 | Limitation à 80 km/h | Chaymae |
| 3 | 9 | Dépassement interdit | Chaymae |
| 4 | 13 | Cédez le passage | Marwan |
| 5 | 14 | Stop | Marwan |
| 6 | 17 | Sens interdit | Marwan |
| 7 | 25 | Travaux | Marwan |
| 8 | 27 | Piétons (danger) | Chaymae |
| 9 | 40 | Sens giratoire obligatoire | Chaymae |

## 4. Stratégie de données et contrainte C4 (anti-fuite)

Pour respecter la contrainte **C4**, le jeu principal **GTSRB** (10 classes) est découpé **par séquence/piste physique (`track_id`)** avec graine fixée (`seed = 42`, script `scripts/prepare_gtsrb.py`) :
- **Train** : 11 160 images (372 pistes) · **Validation** : 2 760 images (92 pistes) · **Test principal** : 4 560 images (`GTSRB_Final_Test`).
- Le contrôle automatique par hachage **SHA-256** a mis en évidence 8 doublons exacts issus de la piste Stop `00014_00023` dans GTSRB brut ; cette piste complète (30 images) a été retirée de l'entraînement, garantissant **0 piste partagée** et **0 doublon exact** entre les jeux (vérifié par 8 tests `pytest`).
- **Test externe** : 50 photos prises au Maroc (5/classe, plaques et visages floutés ; complétées si nécessaire par des images sous licence libre documentées) et 20 images floues/hors sujet/inconnues pour calibrer le doute (F4).
