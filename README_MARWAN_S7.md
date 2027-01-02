# Marwan S7 — agent et moniteur (F9–F11, F16)

Lancer l'application depuis la racine du projet :

```powershell
python -m pip install -r requirements.txt
python -m streamlit run src/app/vision_app.py
```

Ouvrir la page **Assistant** dans la navigation Streamlit.

## Scénarios de démonstration

1. **F9 :** écrire `Quiz sur les panneaux`. Le journal montre uniquement `progression → quiz`, sans appel à `vision`.
2. **F10 :** charger une photo nette d'un panneau, ajuster le cadre rouge, puis écrire `Explique ce panneau et propose un quiz`. Le journal montre `vision → extraction → rag → progression → quiz` lorsque la prédiction est fiable. Une prédiction douteuse arrête le parcours et demande un meilleur cadrage.
3. **F11 :** écrire `Puis-je dépasser ici ?` sans type de route. L'agent demande une précision avant tout appel d'outil. Choisir ensuite le type de route et relancer.
4. **F16 :** dans l'onglet `Moniteur (démo)`, consulter le journal et corriger une question. La banque JSONL est enregistrée localement, puis le quiz charge la version corrigée.

Le graphe LangGraph dispose de cinq outils et limite chaque demande à six appels. Le journal est conservé dans `~/.coderoute/agent_journal.sqlite3`, hors Git. Il ne stocke ni texte de candidat ni octets d'image et peut être effacé dans le moniteur. Le mode moniteur est un compte fictif local de démonstration, sans authentification.

L'outil d'extraction de l'agent utilise un repli rapide à règles déterministes ; le modèle QLoRA F5 reste évalué séparément dans les scripts S6. Les fonctions de gestion de panne, refus au volant et bilan PDF relèvent de la partie S7 de Chaymae.

Tests :

```powershell
python -m pytest tests/test_agent_s7.py -q
```
