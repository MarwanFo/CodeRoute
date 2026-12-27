# Corpus RAG — Code de la route marocain (C6)

Objectif : **au moins 20 documents fiables** (10 par membre en Semaine 4).

## Sources recommandées
- **Loi n° 52-05** portant Code de la route (version consolidée, Bulletin Officiel / Secrétariat Général du Gouvernement)
- Textes d'application (décrets et arrêtés : signalisation routière, limitations de vitesse, permis à points, infractions)
- Guides et supports pédagogiques publics de la **NARSA** (Agence Nationale de la Sécurité Routière)

## Règles de saisie (`inventory.csv`)
Pour chaque PDF/document ajouté dans ce dossier, renseigner une ligne dans `inventory.csv` avec :
- `doc_id` : identifiant court (ex. `DOC_01`)
- `title` : titre officiel complet
- `organization` : organisme éditeur (ex. `SGG / Royaume du Maroc`, `NARSA`)
- `publication_date` : date de publication ou mise à jour (`YYYY-MM-DD` ou `YYYY`)
- `url` : lien public officiel vérifié
- `license_or_rights` : statut / droits d'utilisation
- `local_file` : nom du fichier dans `data/rag_corpus/`
- `owner` : `Marwan` ou `Chaymae`
- `status` : `collected` ou `indexed`
