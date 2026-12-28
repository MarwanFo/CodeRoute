# Note de cadrage — Projet 8 : CodeRoute (Partie 2 — Chaymae)

> *Seconde moitié (~1 page) rédigée par Chaymae. Complète `docs/note_de_cadrage_marwan.md` pour constituer la note de cadrage de 2 pages (livrable Semaine 1).*

## 5. Architecture technique et pile 100 % gratuite (C1–C2)

L'architecture retenue repose exclusivement sur des bibliothèques open-source et du calcul gratuit (GPU local ou Google Colab / Kaggle) :

- **Module Vision (PyTorch — F1 à F4, C3)** : comparaison sur le même jeu de test d'un **CNN from scratch** (`TrafficSignCNN`, Marwan) et d'un **modèle pré-entraîné** (ex. `ResNet18` ou `MobileNetV3-Small`, Chaymae), enrichis d'une carte **Grad-CAM** (F3) et d'un **seuil de confiance calibré sur la validation** pour signaler le doute et demander un recadrage (F4).
- **Module RAG (F6 à F8, C6)** : constitution d'un corpus d'au moins **20 documents officiels** (Loi n° 52-05, textes d'application, supports publics de la NARSA) indexés localement avec des embeddings multilingues open-source et **FAISS/Chroma**. Chaque réponse affiche les passages consultables, cite le document, sa date et la page/section, et renvoie explicitement « information non trouvée » hors corpus.
- **Module Fine-Tuning NLP (F5, C5)** : affinage par **LoRA / QLoRA** d'un LLM ouvert de 1 à 3 milliards de paramètres sur 400 messages fictifs (300 train, 50 val, 50 test annotés à la main) afin d'extraire un JSON valide (`panneau`, `situation`, `type_de_route`, `question`), comparé au few-shot.
- **Module Agent & Application (F9 à F16, C7–C12)** : orchestration via **LangGraph** (4 à 5 outils, plafond strict de 6 appels/demande), interface **Streamlit** avec recadrage interactif, banque de 100 questions relues par les deux membres, historique **SQLite supprimable** (C12), bilan **PDF** (F15) et onglet moniteur avec journal d'outils et édition de questions (F16).

## 6. Protocole d'évaluation et objectifs techniques

Le jeu de test principal GTSRB et les 50 photos externes ne servent **jamais** au réglage des hyperparamètres ni au choix du seuil de doute.

| Composant | Protocole | Objectif cible |
|---|---|---|
| Vision (CNN scratch / pré-entraîné) | GTSRB 10 classes (test principal) | F1 macro ≥ 0,90 / ≥ 0,95 |
| Généralisation & doute | 50 photos Maroc/externes + 20 images difficiles | Mesurer l'écart + ≥ 14/20 doute signalé |
| RAG & prompts | 3 prompts (30 Q), 40 Q recherche, 20 réponses relues | Rappel@5 ≥ 0,80 · Fidélité ≥ 80 % |
| Fine-tuning (F5) | 50 messages manuels vs few-shot | JSON valide ≥ 95 % + gain F1 |
| Agent & prudence | 20 scénarios (5 pannes) + 5 demandes au volant/juridique | ≥ 15/20 réussis · 5/5 refus corrects |

## 7. Planning 8 semaines et répartition équilibrée (50 / 50)

| Semaine | Marwan (50 %) | Chaymae (50 %) |
|---|---|---|
| **S1** | 5 classes (Stop, Cédez, Sens interdit, 30, Travaux) : 25 photos + 10 difficiles, cadrage P1 | 5 classes (50, 80, Dépassement, Piétons, Giratoire) : 25 photos + 10 difficiles, cadrage P2 |
| **S2** | Entraînement CNN from scratch (PyTorch) + courbes | Vérification découpage commun + entraînement modèle pré-entraîné (PyTorch) |
| **S3** | Chargement ≤ 10 Mo, recadrage, Top 3 (F1–F2) + tableau comparatif | Grad-CAM (F3), seuil de doute (F4), évaluation 50 photos + 20 difficiles |
| **S4** | 10 documents RAG + indexation + passages consultables (F6) | 10 documents RAG + réponses sourcées et hors-corpus (F7–F8) · **Démo 5 min** |
| **S5** | Rappel@5 (40 Q) + 200 messages F5 + relecture 20 réponses RAG | 3 stratégies de prompt (30 Q) + 200 messages F5 + relecture 20 réponses RAG |
| **S6** | Fine-tuning QLoRA (F5) + 50 questions quiz | Outil quiz + historique SQLite + mémoire (F14) + 50 questions quiz |
| **S7** | Routage/enchaînement/clarification (F9–F11) + logs/moniteur (F16) | Gestion pannes (F12) + refus volant (F13) + bilan PDF (F15) |
| **S8** | 10 scénarios agent, ≥ 4 tests, moitié du rapport | 10 scénarios agent, ≥ 4 tests, moitié du rapport · **Vidéo 3 min** |

## 8. Risques principaux et mesures d'atténuation

- **Équipe de 2 étudiants (cahier des charges prévu pour 3–4)** : priorité absolue aux 16 fonctions obligatoires (F1–F16) ; aucune option (O1–O4) ne sera lancée avant leur validation complète.
- **Décalage de domaine Allemagne → Maroc** : augmentation de données (luminosité, rotation légère), priorité donnée aux règles marocaines dans le RAG et analyse détaillée des confusions `30 / 50 / 80` dans le rapport.
- **Latence (< 30 s, C8) et sécurité (C11)** : mise en cache des modèles en mémoire, garde-fou immédiat (0 appel d'outil) pour les demandes au volant, et délimitation stricte des documents RAG contre l'injection de prompt.
