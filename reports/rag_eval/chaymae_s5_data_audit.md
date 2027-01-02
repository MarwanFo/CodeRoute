# Audit préparatoire S5 — données d'extraction de Chaymae

Contrôle automatique des fichiers `finetune/train_draft.jsonl` et `finetune/val_draft.jsonl` du commit `5d32b1e` :

| Contrôle | Résultat |
|---|---:|
Exemples train | 150 |
Exemples validation | 25 |
Entrées distinctes (train + validation) | 175 / 175 |
Sorties conformes à `data/finetune/schema.json` | 175 / 175 |
Panneaux pris en charge | 10 / 10 (15 exemples chacun) |
Messages sans panneau | 25 |

Les exemples ont été créés avec quelques gabarits et 15 contextes réutilisés. La validité du schéma ne prouve pas que les formulations sont naturelles ou que les annotations sont correctes. Les types de route sont déséquilibrés : 65 `intersection`, 50 `agglomeration`, 35 `hors_agglomeration`, 20 `zone_travaux` et 5 `autoroute`.

Ces fichiers restent des **brouillons générés**. Chaymae doit les relire, corriger les scènes discutables et diversifier la formulation avant un entraînement F5. Le fichier `finetune/test_25_MANUAL_TO_FILL.csv` contient 25 thèmes et des colonnes vides ; aucun des 25 messages de test manuels requis n'est encore présent. Ne pas présenter les 25 lignes vides comme un jeu de test.
