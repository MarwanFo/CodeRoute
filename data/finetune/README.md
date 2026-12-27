# Données de Fine-Tuning (F5 / C5)

Objectif : **400 messages fictifs de candidats** répartis en :
- `train.jsonl` : **300 exemples** (150 Marwan + 150 Chaymae — génération assistée par LLM permise, relue)
- `val.jsonl` : **50 exemples** (25 Marwan + 25 Chaymae)
- `test.jsonl` : **50 exemples** (25 Marwan + 25 Chaymae — **obligatoirement écrits et annotés à la main**)

## Format JSONL attendu (une ligne = un objet JSON)

```json
{"input": "J'arrive à un panneau cédez le passage en ville et un piéton traverse, je dois faire quoi ?", "output": {"panneau": "Cédez le passage", "situation": "approche d'une intersection avec piéton engagé", "type_de_route": "agglomeration", "question": "Quelle est la conduite à tenir face à un cédez le passage lorsqu'un piéton traverse ?"}}
```

Voir `schema.json` pour la validation automatique des clés et valeurs autorisées.
