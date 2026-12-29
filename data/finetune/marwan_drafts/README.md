# Brouillons F5 de Marwan — S5

Le script `scripts/prepare_marwan_f5_drafts.py` prépare **150 exemples d'entraînement** et **25 exemples de validation** au format `input` / `output` décrit par `data/finetune/schema.json`. Les 10 panneaux pris en charge sont représentés. Les exemples sont générés avec des gabarits et une annotation assistée : **ils ne sont pas encore relus ni validés par Marwan**.

Le fichier `test_topic_seeds.jsonl` contient 25 **idées de contexte sans message ni annotation**. Ce n'est pas un jeu de test. Le cahier demande 25 messages de test écrits et annotés à la main par Marwan ; ils restent à créer avant l'entraînement ou une évaluation F5 crédible. Chaymae prépare séparément ses 200 messages.

Avant d'intégrer ces brouillons aux fichiers partagés `train.jsonl` et `val.jsonl` :

1. Relire chaque message et chaque sortie ; réécrire les formulations répétitives et les scènes peu réalistes.
2. Contrôler que `type_de_route` est explicitement déductible du message et que `panneau` correspond bien à la formulation visible.
3. Ajouter des messages sans panneau, ambigus et hors des dix classes : ces brouillons ne couvrent que les dix panneaux et sous-représentent les cas difficiles.
4. Écrire et annoter manuellement les 25 messages de test dans un fichier distinct ; ne pas utiliser les idées de contexte comme exemples déjà validés.

Reproduction : `.venv/Scripts/python scripts/prepare_marwan_f5_drafts.py`.
