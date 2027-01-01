# Banque quiz S6 de Marwan

`marwan_50_s6.jsonl` contient 50 QCM, cinq par document de `data/rag_corpus/marwan/`. Chaque item contient trois choix, une réponse, une explication, la date, le titre, la section et l'URL de sa source NARSA locale. Les réponses sont réparties entre les trois positions (18 / 16 / 16). Les 50 items passent `quiz_bank_schema.json` et les identifiants GTSRB appartiennent aux dix classes du projet.

Les questions ont été rédigées avec assistance IA et contrôlées contre les documents locaux. `reviewed_by` indique deux contrôles IA, pas deux personnes distinctes. Une relecture de l'équipe peut compléter cet historique avant l'utilisation dans un quiz public.

Pour régénérer la banque :

```powershell
.\.venv\Scripts\python.exe scripts\prepare_marwan_quiz_s6.py
```
