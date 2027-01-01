# S6 Marwan — F5 QLoRA et comparaison few-shot

## Données et protocole

- Modèle : `Qwen/Qwen2.5-1.5B-Instruct` déjà téléchargé dans le cache local.
- 300 exemples train, 50 validation, 50 test dans `data/finetune/s6/`. Les 25 nouveaux tests de Marwan sont dans `data/finetune/marwan_drafts/test_25_ai_assisted.jsonl`.
- Les 400 entrées sont distinctes après normalisation Unicode/espaces. Sur TF-IDF caractères (3–5 grammes), la similarité maximale test/train est **0,389**, sans paire ≥ 0,9. Quatre exemples validation/train sont en revanche très proches (≥ 0,9) ; la faible perte validation peut donc surestimer la généralisation.
- Baseline : modèle de base avec quatre exemples few-shot tirés du train. QLoRA : même modèle, adaptation 4 bits NF4, rang 8, alpha 16, calcul bf16, trois epochs. Meilleur checkpoint choisi avec la validation. Les mêmes 50 tests servent aux deux méthodes.
- Métrique `slot_mean_f1` : moyenne de l'exactitude du panneau, du F1 en mots de la situation, de l'exactitude du type de route et du F1 en mots de la question. Le F1 en mots pénalise des reformulations correctes différentes de la cible ; il ne mesure pas seul la qualité sémantique.

## Résultats du modèle brut

| Mesure sur 50 tests | Few-shot | QLoRA |
|---|---:|---:|
| JSON syntaxiquement analysable | 50/50 | 50/50 |
| Quatre champs et valeurs conformes au schéma | 40/50 (80 %) | 42/50 (84 %) |
| F1 moyen des quatre champs | 0,3441 | 0,3435 |
| Panneau exact | 46 % | 42 % |
| Type de route exact | 36 % | 52 % |

**Le modèle QLoRA brut n'atteint pas la cible de 95 % de conformité au schéma et ne montre pas de gain F1 global.** Il apprend mieux le type de route, mais répond souvent `30` plutôt que `Limitation à 30 km/h`, ou écrit `route nationale` plutôt que `hors_agglomeration`. La validation finale a une perte de 0,00479, mais ne prédit pas la performance sur les questions rédigées autrement.

## Pipeline avec garde de schéma identique pour les deux méthodes

`src/nlp/f5_schema.py` lit un panneau explicitement nommé dans le message et ramène les variantes de route aux six valeurs du schéma. Si la sortie ne contient pas les deux champs textuels essentiels, le pipeline la rejette. La même règle est appliquée aux prédictions few-shot et QLoRA, avec les sorties sauvegardées dans `reports/f5_s6/full/*_pipeline_predictions.jsonl`.

| Mesure sur 50 tests | Few-shot + garde | QLoRA + garde |
|---|---:|---:|
| Sorties conformes au schéma | 50/50 (100 %) | 50/50 (100 %) |
| F1 moyen des quatre champs | 0,5220 | **0,5548** |
| Panneau exact | 98 % | 98 % |
| Type de route exact | 42 % | **68 %** |
| F1 en mots de la situation | **0,3590** | 0,2874 |
| F1 en mots de la question | **0,3292** | 0,2720 |

Le gain moyen du pipeline QLoRA est **+0,0328**, surtout sur `type_de_route`. Le modèle fine-tuné reste moins bon que le few-shot pour reformuler la situation et la question. **Ces scores du pipeline sont exploratoires** : la garde a été finalisée après inspection des sorties brutes sur ces 50 tests. Il faudra un nouveau lot jamais consulté pour confirmer ce gain avant de déclarer l'objectif atteint indépendamment.

## Reproduction et fichiers

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-f5.txt
.\.venv\Scripts\python.exe scripts\prepare_f5_s6.py
.\.venv\Scripts\python.exe scripts\train_f5_qlora.py --epochs 3
.\.venv\Scripts\python.exe scripts\evaluate_f5_s6_pipeline.py
.\.venv\Scripts\python.exe scripts\predict_f5.py --text "Je vois un STOP à une intersection vide. Dois-je m'arrêter ?"
```

Les métriques brutes sont dans `reports/f5_s6/full/summary.json`, celles du pipeline dans `reports/f5_s6/full/pipeline_summary.json`. L'adaptateur de 37 Mo est dans `models/adapters/f5_s6_qlora/` (ignoré par Git) ; le script de téléchargement du modèle de base est `prompts/download_qwen_model.py`. Pic mesuré : 2,66 Go de mémoire GPU allouée par PyTorch. La durée de l'inférence de 50 tests était d'environ 206 s pour few-shot et 332 s pour QLoRA sur le GPU local.

La banque de 50 questions quiz de Marwan pour cette semaine est `data/quiz/marwan_50_s6.jsonl`.
