# Notebooks d'entraînement et d'évaluation (C2, C3, C5)

Chaque notebook doit être exécutable sur GPU gratuit (Colab / Kaggle) avec graine fixée (`seed=42`) et temps d'exécution consigné :

1. `01_cnn_scratch_gtsrb.ipynb` — CNN PyTorch from scratch sur les 10 classes GTSRB (objectif F1 macro ≥ 0,90)
2. `02_pretrained_gradcam_gtsrb.ipynb` — Modèle pré-entraîné PyTorch + Grad-CAM + seuil de doute + évaluation 50 photos marocaines & 20 images difficiles (objectif F1 macro ≥ 0,95)
3. `03_finetune_qlora_extraction.ipynb` — Fine-tuning LoRA/QLoRA d'un LLM ouvert 1–3B pour l'extraction JSON F5 + comparaison few-shot
