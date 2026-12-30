# CodeRoute — suite S5 de Chaymae

Ce dossier contient **uniquement des fichiers nouveaux** à copier à la racine du clone CodeRoute de Chaymae. Les fichiers déjà poussés dans son commit `5d32b1e` (`finetune/train_draft.jsonl`, `prompts/questions_30.jsonl`, `relecture/review_20_chaymae.csv`, etc.) ne sont pas recopiés.

## Ce qui est prêt et vérifié

- `prompts/run_local_transformers.py` : exécute les **trois prompts déjà présents** sur les **mêmes 30 questions et mêmes top 5 passages**, avec `Qwen/Qwen2.5-1.5B-Instruct` sur GPU si disponible. Les 90 sorties sont sauvegardées au fur et à mesure ; le script reprend après interruption.
- `prompts/download_qwen_model.py` : télécharge le modèle dans le cache utilisateur, **hors Git**.
- `finetune/test_25_MANUAL_TO_FILL.csv` : 25 lignes de travail avec thèmes, mais **aucun message de test ni annotation prétendument manuelle**. `finetune/convert_manual_test.py` refuse l'export tant que Chaymae n'a pas complété et vérifié les 25 lignes.
- `relecture/precheck_20_FOR_REVIEW.csv` : contrôle automatique des 20 réponses communes. Le passage exact attendu figure dans le top 5 pour **17/20** ; les documents cités font partie des documents retrouvés pour **20/20** ; **6** réponses ont un début de phrase possiblement tronqué. Ce sont des signaux de vérification, **pas des notes humaines**. `relecture/summarize_review_20.py` calcule des taux seulement après remplissage de la feuille de relecture déjà présente dans le dépôt.

`run_local_transformers.py --validate-only` a confirmé les **30 questions**, les **3 stratégies** et les passages attendus. La comparaison générative complète **n'a pas été exécutée sur le PC de Marwan** : les poids du modèle, environ 3 Go, se téléchargeaient à environ 0,3 Mo/s. Aucun score de prompt ou choix final n'est donc revendiqué ici.

## À faire par Chaymae pour terminer S5

Depuis son clone CodeRoute à jour, après avoir copié le contenu de ce dossier à la racine :

```powershell
.\.venv\Scripts\python.exe prompts\download_qwen_model.py
.\.venv\Scripts\python.exe prompts\run_local_transformers.py --project-root .
```

Le script génère `prompts/prompt_results_transformers.jsonl`, `prompts/review_90.csv` et `prompts/summary_transformers.json`. Chaymae relit les **90 réponses** dans `review_90.csv`, remplit `fidele_0_1`, `pertinent_0_1` et les notes, puis lance le script déjà présent `prompts/summarize_review.py`. Elle choisit un prompt à partir des mesures et de cas concrets dans `prompt_comparison_report_TEMPLATE.md`. La vérification automatique des citations ne démontre pas à elle seule la fidélité d'une réponse.

Pour F5, Chaymae relit et corrige ses 150 brouillons train et 25 brouillons validation déjà dans le dépôt. Elle écrit et annote **elle-même** les 25 messages de test dans `finetune/test_25_MANUAL_TO_FILL.csv`. Elle met `verifie_par_chaymae` à `oui` après vérification, puis exécute :

```powershell
.\.venv\Scripts\python.exe finetune\convert_manual_test.py
```

Pour les 20 réponses RAG, elle remplit **indépendamment** les colonnes d'avis dans `relecture/review_20_chaymae.csv`, puis exécute :

```powershell
.\.venv\Scripts\python.exe relecture\summarize_review_20.py --input relecture\review_20_chaymae.csv
```

Comparer ensuite ses avis avec ceux de Marwan et résoudre les désaccords avant un bilan commun.

## Fichiers à ajouter au prochain commit de préparation

```powershell
git add -- README_CHAYMAE_S5_SUITE.md finetune/prepare_manual_test_sheet.py finetune/test_25_MANUAL_TO_FILL.csv finetune/convert_manual_test.py prompts/run_local_transformers.py prompts/download_qwen_model.py relecture/precheck_20.py relecture/precheck_20_FOR_REVIEW.csv relecture/summarize_review_20.py
git commit -m "Prepare Chaymae S5 local prompt evaluation and manual review sheets"
git pull --rebase origin main
git push origin main
```

Après la génération et la relecture, pousser les **résultats réellement produits** dans un autre commit, avec le rapport complété. Ne pas committer les poids du modèle ni des annotations présentées comme manuelles avant validation humaine.
