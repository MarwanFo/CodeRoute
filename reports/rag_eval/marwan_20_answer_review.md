# Relecture initiale de 20 réponses RAG — Marwan, S5

Jeu partagé proposé pour la double relecture : questions **M01 à M20** de `marwan_40_questions.jsonl`. Réponses produites par `CitedRAGAnswerer` avec le backend déterministe `extractive`, sans Ollama, dans `marwan_20_answers.jsonl`. Cette feuille documente une **prélecture effectuée par l'assistant pour préparer le travail de Marwan** ; elle ne se substitue à la relecture personnelle ni de Marwan ni de Chaymae. Les jugements ci-dessous concernent la réponse affichée, pas seulement la présence d'une citation.

| ID | Relecture | Observation principale |
|---|---|---|
| M01 | À corriger | La première citation commence au milieu d'un mot ; la raison de ralentir est seulement implicite. |
| M02 | À corriger | Prévention aux abords des écoles bien citée, mais les gestes concrets demandés ne sont pas clairement listés ; une citation estivale est hors contexte. |
| M03 | À corriger | Le bon sujet est trouvé dans un autre document ; une phrase commence au milieu d'un mot. |
| M04 | À corriger | La réponse n'énonce pas directement « regarder à gauche et à droite », présent dans la source. |
| M05 | À corriger | Conseils variés mais les habitudes de base, dont respecter panneaux et limitations, ne sont pas prioritaires. Une phrase est tronquée. |
| M06 | À corriger | La conduite de nuit ou sous la pluie est évoquée, mais le ralentissement et la vigilance accrus ne sont pas exprimés clairement. Une phrase est tronquée. |
| M07 | Satisfaisante | La voie de gauche est décrite comme temporaire, pour dépasser puis revenir à droite, avec citations pertinentes. |
| M08 | À corriger | Tension entre usagers citée, mais les risques précis (dépassement par la droite, changements brusques) manquent. |
| M09 | À corriger | Fonction préventive évoquée sans répondre nettement aux cas « panne, malaise, accident » ; deux citations sur la fatigue détournent la réponse. |
| M10 | À corriger | Le contournement des bouchons est écarté, mais les risques pour les véhicules immobilisés et les secours sont peu expliqués ; citations secondaires hors sujet. |
| M11 | À corriger | La buée est citée, mais la gêne sur les rétroviseurs est omise et deux lignes s'éloignent de la question. |
| M12 | À corriger | Le premier passage porte sur les camions, non sur la chaussée mouillée ; deux extraits sont tronqués. |
| M13 | Satisfaisante | Baisse de visibilité et apparition d'obstacles expliquées à partir du document brouillard. |
| M14 | À corriger | Feux antibrouillard mentionnés, mais l'augmentation de la distance de sécurité demandée est absente. |
| M15 | À corriger | Deux extraits commencent au milieu d'un mot ; la relation entre vitesse, énergie et gravité du choc n'est pas expliquée clairement. |
| M16 | À corriger | L'impression de toute-puissance est pertinente, mais un extrait tronqué dégrade la réponse. |
| M17 | Satisfaisante | La consigne concernant le smartphone est claire et reliée aux risques de distraction. |
| M18 | À corriger | La fatigue n'est pas expliquée ; une citation porte sur le non-respect général du code. |
| M19 | Satisfaisante | La distance de freinage plus longue du camion répond au cœur de la question, malgré une citation secondaire peu utile. |
| M20 | À corriger | Les pleins phares sont mentionnés sans expliquer l'éblouissement du conducteur en face ; une citation sur le freinage des camions est hors sujet. |

**Bilan provisoire de l'assistant : 4 réponses satisfaisantes et 16 à corriger.** C'est une appréciation qualitative sur ce lot précis, pas une estimation statistique de fidélité du système. Les citations sont présentes sur les 20 réponses, mais leur présence ne garantit ni la pertinence ni une formulation complète.

## Causes et corrections à essayer

1. Le découpage à 650 caractères avec chevauchement peut créer des morceaux démarrant au milieu d'un mot. Découper sur frontières de phrases ou de mots avant la génération de réponses.
2. Le backend extractif sélectionne jusqu'à trois phrases indépendantes selon leur recouvrement lexical. Il peut privilégier un mot commun (`freiner`, `fatigue`) au détriment de l'intention de la question. Reclasser les phrases candidates par pertinence, puis limiter les citations hors sujet.
3. Vérifier la réponse contre les éléments demandés dans la question (par exemple « feux **et** distance ») avant de l'afficher. Si la source récupérée ne couvre pas tous les éléments, signaler la partie non trouvée.
4. Faire relire **les mêmes 20 lignes** à Chaymae, conserver son avis séparément et résoudre les désaccords avant de publier un score de fidélité à deux évaluateurs.
