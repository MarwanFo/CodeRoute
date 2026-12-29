# Évaluation du retriever RAG — Marwan, S5

## Protocole

- Jeu figé de **40 questions en français**, deux par document, couvrant les 20 documents NARSA du corpus local. Chaque question possède un `expected_chunk_id` vérifié dans `chunks.jsonl` et une URL source.
- Index évalué : `data/rag_index/faiss.index`, **139 passages**, modèle `intfloat/multilingual-e5-small`. Exécution locale avec le modèle déjà en cache, sans reconstruire l'index.
- Une question est réussie si son **passage attendu exact** figure parmi les cinq premiers passages renvoyés par `RuleRetriever.search`. Le rappel au niveau document est donné séparément, sans le substituer au rappel au niveau passage. Une question possède un seul passage attendu, donc le Recall@5 est ici égal au hit rate sur les 40 questions.
- Commande de reproduction : `.venv/Scripts/python scripts/evaluate_rag_recall.py` (Windows). Les empreintes SHA-256 de l'index et des questions figurent dans le JSON de résultats.

## Résultats

| Mesure | Résultat |
|---|---:|
| Passages attendus trouvés dans le top 5 | **36 / 40** |
| Recall@5 au niveau passage | **90,0 %** |
| Documents attendus trouvés dans le top 5 | 38 / 40 |
| Recall@5 au niveau document | 95,0 % |
| MRR@5 au niveau passage | 0,7183 |
| Questions portant sur les documents de Marwan | 19 / 20 passages trouvés |
| Questions portant sur les documents de Chaymae | 17 / 20 passages trouvés |

Le seuil de 0,80 inscrit dans la note de cadrage est atteint **sur ce jeu de 40 questions**. Le résultat n'est pas une mesure de la qualité des réponses générées, ni une garantie sur de nouvelles questions.

## Analyse des quatre échecs exacts

| Question | Passage attendu | Ce que le top 5 contient | Interprétation |
|---|---|---|---|
| M01 — ralentir près d'une école | `DOC_11_s2_c1` | Cinq autres passages du même document, dont `DOC_11_s3_c1` (consigne de ralentir) et `DOC_11_s3_c4` (enfant pouvant surgir) | Le bon document et des éléments de réponse sont présents ; plusieurs passages proches se concurrencent. Échec du repérage exact. |
| M03 — rôle des passages piétons | `DOC_12_s2_c1` | Cinq passages du document `DOC_07` consacrés aussi aux passages piétons | Confusion entre deux documents très similaires. `DOC_07_s2_c1` répond à la question, mais la source attendue n'est pas récupérée. |
| M12 — freinage sur chaussée mouillée | `DOC_16_s3_c1` | `DOC_16_s3_c2`, `DOC_16_s2_c1` et `DOC_16_s2_c2`, plus un passage sur les camions classé premier | Le bon document est retrouvé, avec des passages voisins sur l'adhérence et le freinage, mais le premier résultat hors sujet partiel semble attiré par le mot « freiner ». |
| M26 — adapter la vitesse à la météo | `DOC_03_s3_c1` | Plusieurs passages du document `DOC_16` sur la pluie et la chaussée | La requête généraliste a été orientée vers un document spécialisé sur la pluie. Le document attendu n'apparaît pas, même si `DOC_16_s3_c1` apporte un conseil pertinent. |

Trois de ces quatre questions possèdent des passages alternatifs utiles dans le top 5, mais **ils ne sont pas comptés comme succès** selon le protocole fixé avant l'exécution. Cela montre la limite d'une annotation à un seul passage attendu lorsque les sources se recouvrent.

## Suites proposées

1. Ajouter une annotation secondaire des passages *également acceptables*, relue par les deux membres, puis publier un second score sans modifier le score strict ci-dessus.
2. Réduire la redondance des passages issus d'un même document dans le top 5, par exemple avec une diversification par document. Vérifier l'effet sur les 40 questions et sur un nouveau jeu indépendant.
3. Examiner le découpage des passages de `DOC_11` et `DOC_16` : certains morceaux se chevauchent et se terminent au milieu d'un mot ou d'une phrase. Reconstruire l'index après correction, puis comparer les résultats sur ce même jeu **et** sur des questions nouvelles.

Fichiers : `data/rag_eval/marwan_40_questions.jsonl` (questions et passages attendus), `reports/rag_eval/marwan_40_results.csv` (classement de chaque question), `reports/rag_eval/marwan_40_summary.json` (scores et empreintes).
