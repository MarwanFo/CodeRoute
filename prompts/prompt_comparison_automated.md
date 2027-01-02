# Comparaison automatique des trois prompts — S5 Chaymae

Modèle : `Qwen/Qwen2.5-1.5B-Instruct`. Les trois stratégies ont traité les mêmes 30 questions (24 couvertes, 6 hors corpus) avec les mêmes cinq passages par question. Génération gloutonne (`temperature=0`).
Empreinte des questions : `1979ee5476148751589b8e570d9d1669fef37fc905ba4791753d4d1a7998bceb`. Empreinte de l'index FAISS : `9eede3ed247d608da4bac47a77c7d4885128678dc09c212895e398ff58c98f5e`.

| Stratégie | Réponses sur 24 questions couvertes | Réponses avec citations présentes dans le contexte /24 | Abstentions hors corpus /6 | Citations hors contexte | Latence moyenne |
|---|---:|---:|---:|---:|---:|
| A_zero_shot | 24/24 | 0/24 | 6/6 | 0 | 3472 ms |
| B_contraintes_sources | 19/24 | 5/24 | 6/6 | 0 | 1911 ms |
| C_exemples | 21/24 | 1/24 | 6/6 | 0 | 3290 ms |

**Ces indicateurs ne mesurent pas la vérité ni la fidélité des réponses.** Une citation peut pointer vers un document pertinent sans justifier la phrase générée. Chaymae doit lire et noter les 90 réponses dans `review_90.csv`, puis exécuter `summarize_review.py` avant de choisir le prompt final.

Le passage attendu exact était déjà présent dans le top 5 pour 20/24 questions couvertes lors du précontrôle. Les erreurs de récupération sont communes aux trois stratégies et ne prouvent pas un effet du prompt.

### A_zero_shot

- Questions couvertes avec abstention : aucune
- Questions hors corpus sans abstention : aucune
- Citations vers un document absent des passages : aucune
- Latence médiane : 3096 ms

### B_contraintes_sources

- Questions couvertes avec abstention : C08, C10, C17, C19, C24
- Questions hors corpus sans abstention : aucune
- Citations vers un document absent des passages : aucune
- Latence médiane : 1598 ms

### C_exemples

- Questions couvertes avec abstention : C17, C19, C23
- Questions hors corpus sans abstention : aucune
- Citations vers un document absent des passages : aucune
- Latence médiane : 3243 ms

