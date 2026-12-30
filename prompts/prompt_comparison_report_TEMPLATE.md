# Comparaison des prompts — rapport à remplir après exécution

Modèle Ollama et version : **à renseigner**  
Index RAG (date/empreinte) : **à renseigner**  
30 questions : 24 couvertes + 6 hors corpus, mêmes top 5 passages pour A/B/C.  
Température : 0 ; seed : 42.

| Stratégie | Fidélité manuelle /30 | Pertinence manuelle /30 | Citations valides /24 | Abstentions hors corpus /6 | Latence moyenne |
|---|---:|---:|---:|---:|---:|
| A — zero shot | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |
| B — contraintes de sources | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |
| C — exemples | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |

## Décision motivée

Stratégie retenue : **à choisir après mesure**.

Justification : citer au moins deux cas concrets d'erreur ou de réussite dans `review_90.csv`. Prioriser la fidélité aux passages et l'abstention correcte ; vérifier aussi la pertinence et la latence. Les indicateurs automatiques de citation ne suffisent pas à prouver qu'une réponse est vraie.

Limite : les 30 questions sont fixes et en partie reprises du benchmark RAG de Marwan. Répéter l'expérience sur des questions nouvelles avant de généraliser le résultat.
