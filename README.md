# CodeRoute — Tuteur Intelligent du Code de la Route Marocain

**Projet 8 · Sécurité routière** — Deep Learning (PyTorch), Vision par ordinateur, RAG, Fine-Tuning (LoRA/QLoRA) et IA Agentique.

> **Avertissement de sécurité (F13 / C12)** : CodeRoute est un outil pédagogique de révision uniquement. **Ne jamais utiliser pendant la conduite.** Les règles citées proviennent du Code de la route marocain (Loi 52-05) et des documents publics de la NARSA.

---

## Installation rapide (≤ 5 commandes — C9)

```bash
git clone <url-du-depot> CodeRoute && cd CodeRoute
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python scripts/prepare_gtsrb.py
```

Pour lancer la suite de tests automatisés (C10) :

```bash
pytest -v
```

---

## Structure du dépôt

```text
CodeRoute/
├── data/
│   ├── raw/                  # Données brutes téléchargées (ignorées par Git)
│   ├── splits/               # Manifestes reproductibles train/val/test + rapport C4
│   ├── moroccan_signs/       # 50 photos marocaines (5 par classe, plaques/visages floutés)
│   ├── hard_images/          # 20 images floues / hors sujet / inconnues (F4)
│   ├── rag_corpus/           # ≥ 20 documents officiels (Loi 52-05, NARSA) + inventaire (C6)
│   ├── finetune/             # 400 messages JSON (300 train / 50 val / 50 test manuel) (F5)
│   └── quiz/                 # Banque de 100 questions vérifiées par 2 membres
├── notebooks/                # Notebooks Colab/Kaggle (CNN scratch, pré-entraîné, QLoRA)
├── scripts/                  # Scripts de préparation et vérification des données
├── src/
│   ├── config.py             # Constantes partagées (10 classes GTSRB, seed=42)
│   ├── vision/               # Modèles PyTorch, Grad-CAM, détection de doute (F1–F4)
│   ├── rag/                  # Indexation, recherche, citations, hors-corpus (F6–F8)
│   ├── nlp/                  # Extraction JSON fine-tunée (F5)
│   ├── agent/                # Orchestration outils, clarifications, sécurité (F9–F13)
│   └── app/                  # Interface, quiz, SQLite, bilan PDF, moniteur (F14–F16)
├── tests/                    # Tests automatisés pytest (C10)
├── requirements.txt          # Dépendances versionnées (C9)
└── TACHES_*.md               # Feuilles de route de l'équipe
```

---

## Les 10 classes sélectionnées (GTSRB)

| Indice | ID GTSRB | Slug | Libellé (FR) | Responsable |
|---:|---:|---|---|---|
| 0 | 1 | `01_speed_limit_30` | Limitation à 30 km/h | Marwan |
| 1 | 2 | `02_speed_limit_50` | Limitation à 50 km/h | Chaymae |
| 2 | 5 | `05_speed_limit_80` | Limitation à 80 km/h | Chaymae |
| 3 | 9 | `09_no_passing` | Dépassement interdit | Chaymae |
| 4 | 13 | `13_yield` | Cédez le passage | Marwan |
| 5 | 14 | `14_stop` | Stop | Marwan |
| 6 | 17 | `17_no_entry` | Sens interdit | Marwan |
| 7 | 25 | `25_roadworks` | Travaux | Marwan |
| 8 | 27 | `27_pedestrians` | Piétons (danger) | Chaymae |
| 9 | 40 | `40_roundabout` | Sens giratoire obligatoire | Chaymae |

---

## Services utilisés (C1 — 100 % gratuit)

- **Entraînement GPU** : Google Colab / Kaggle (gratuit)
- **Dataset principal** : GTSRB (Institut für Neuroinformatik, Ruhr-Universität Bochum — archive publique ERDA)
- **Embeddings & RAG** : Modèles open-source Hugging Face + FAISS/Chroma local
- **LLM & Fine-Tuning** : Modèle ouvert 1–3B (PEFT / QLoRA) + inférence locale (Ollama / Transformers)
