# CodeRoute — suite S5 de Chaymae

Les fichiers de préparation de Chaymae ont été poussés dans les commits `5d32b1e` et `748dcb9`. Ce document conserve le mode d'emploi des scripts et distingue leurs sorties automatiques des annotations humaines encore attendues.

## Ce qui est prêt et vérifié

- `prompts/run_local_transformers.py` : exécute les **trois prompts déjà présents** sur les **mêmes 30 questions et mêmes top 5 passages**, avec `Qwen/Qwen2.5-1.5B-Instruct` sur GPU si disponible. Les 90 sorties sont sauvegardées au fur et à mesure ; le script reprend après interruption.
- `prompts/download_qwen_model.py` : télécharge le modèle dans le cache utilisateur, **hors Git**.
- `finetune/test_25_MANUAL_TO_FILL.csv` : 25 lignes de travail avec thèmes, mais **aucun message de test ni annotation prétendument manuelle**. `finetune/convert_manual_test.py` refuse l'export tant que Chaymae n'a pas complété et vérifié les 25 lignes.
- `relecture/precheck_20_FOR_REVIEW.csv` : contrôle automatique des 20 réponses communes. Le passage exact attendu figure dans le top 5 pour **17/20** ; les documents cités font partie des documents retrouvés pour **20/20** ; **6** réponses ont un début de phrase possiblement tronqué. Ce sont des signaux de vérification, **pas des notes humaines**. `relecture/summarize_review_20.py` calcule des taux seulement après remplissage de la feuille de relecture déjà présente dans le dépôt.

`run_local_transformers.py --validate-only` a confirmé les **30 questions**, les **3 stratégies** et les passages attendus. La comparaison générative **a été exécutée sur le PC de Marwan** avec le même modèle local pour les 90 combinaisons. Voir `prompts/prompt_results_transformers.jsonl`, `prompts/summary_transformers.json`, `prompts/prompt_comparison_automated.md` et `prompts/prompt_comparison_report.md`. Les trois prompts refusent 6/6 questions hors corpus, mais aucun ne cite correctement assez souvent les documents sur les 24 questions couvertes. Le choix B indiqué dans le rapport est **provisoire**, en attente de la relecture humaine.

## À faire pour terminer S5

Pour reproduire l'expérience sur une autre machine, depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe prompts\download_qwen_model.py
.\.venv\Scripts\python.exe prompts\run_local_transformers.py --project-root .
```

Le script a généré `prompts/prompt_results_transformers.jsonl`, `prompts/review_90.csv` et `prompts/summary_transformers.json`. Chaymae doit relire les **90 réponses** dans `review_90.csv`, remplir `fidele_0_1`, `pertinent_0_1` et les notes, puis lancer `prompts/summarize_review.py`. Une relance du benchmark conserve les notes déjà saisies si les réponses sont identiques ; si les réponses changent, elle s'arrête avant d'écraser la feuille notée. La vérification automatique des citations ne démontre pas à elle seule la fidélité d'une réponse.

Pour F5, un audit automatique des 150 brouillons train et 25 brouillons validation est disponible dans `reports/rag_eval/chaymae_s5_data_audit.md`. Le fichier `finetune/test_25_assistant_draft.jsonl` propose 25 exemples annotés par l'assistant, mais **ne satisfait pas l'exigence de test manuel**. Chaymae relit et corrige ses brouillons, puis écrit et annote **elle-même** les 25 messages de test dans `finetune/test_25_MANUAL_TO_FILL.csv`. Elle met `verifie_par_chaymae` à `oui` après vérification, puis exécute :

```powershell
.\.venv\Scripts\python.exe finetune\convert_manual_test.py
```

Pour les 20 réponses RAG, elle remplit **indépendamment** les colonnes d'avis dans `relecture/review_20_chaymae.csv`, puis exécute :

```powershell
.\.venv\Scripts\python.exe relecture\summarize_review_20.py --input relecture\review_20_chaymae.csv
```

Comparer ensuite ses avis avec ceux de Marwan et résoudre les désaccords avant un bilan commun.

Les poids du modèle restent dans le cache utilisateur, hors Git. Les fichiers de résultats peuvent être relus dans ce dépôt local avant un commit demandé par Marwan. Ne pas présenter les 25 brouillons de l'assistant comme des annotations manuelles de Chaymae.
