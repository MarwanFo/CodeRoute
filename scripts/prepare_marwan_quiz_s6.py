"""Prepare Marwan's 50 source-linked S6 quiz questions from his 10 local NARSA docs."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/rag_corpus"
OUTPUT = ROOT / "data/quiz/marwan_50_s6.jsonl"

# doc_id -> five items: section (0/1), theme, GTSRB id or None,
# question, correct choice, two distractors, source-grounded explanation.
ITEMS = {
    "DOC_01": [
        (0, "Carrefours", None, "Pourquoi faut-il ralentir à l'approche d'un carrefour ?", "Plusieurs flux de circulation peuvent s'y croiser.", "La route y est toujours à sens unique.", "Les feux y sont toujours absents.", "Les flux qui se croisent augmentent le risque de collision."),
        (0, "Priorité", None, "Quel est l'intérêt de respecter les règles de priorité à une intersection ?", "Prévenir les collisions entre usagers.", "Éviter d'utiliser les clignotants.", "Permettre de rouler plus vite.", "La priorité organise les passages et réduit les conflits de trajectoire."),
        (1, "Stop", 14, "Que doit faire un conducteur devant un panneau Stop à une intersection ?", "Marquer un arrêt complet avant de s'engager.", "Ralentir sans s'arrêter si la voie semble libre.", "Accélérer pour dégager l'intersection.", "Le document exige un arrêt complet au Stop avant de s'engager."),
        (1, "Priorité", 13, "À une intersection avec voie principale prioritaire, que doit faire l'usager de la voie secondaire ?", "Céder le passage aux véhicules de la voie principale.", "S'engager en premier dans tous les cas.", "Attendre uniquement les piétons.", "L'usager de la voie secondaire doit laisser passer les véhicules prioritaires."),
        (1, "Conduite défensive", None, "Quel comportement humain accroît le risque à une intersection ?", "La distraction au volant.", "L'anticipation des autres usagers.", "Le maintien d'une distance de sécurité.", "Le document cite notamment la distraction, la fatigue et la vitesse excessive comme facteurs aggravants."),
    ],
    "DOC_02": [
        (0, "Giratoire", 40, "Dans un carrefour à sens giratoire, qui est prioritaire en règle générale ?", "Les véhicules déjà engagés sur l'anneau.", "Les véhicules qui entrent dans l'anneau.", "Le véhicule le plus rapide.", "Le document distingue le giratoire par la priorité donnée aux véhicules dans l'anneau."),
        (0, "Rond-point", 40, "Dans un rond-point sans Cédez le passage à l'entrée, quelle règle de priorité le document indique-t-il ?", "La priorité à droite pour les véhicules qui s'engagent.", "La priorité systématique aux véhicules déjà engagés.", "L'absence totale de priorité.", "Le rond-point décrit applique la priorité à droite, à la différence du giratoire."),
        (1, "Giratoire", 13, "Quels indices annoncent un carrefour giratoire selon le document ?", "Une ligne au sol et un panneau Cédez le passage.", "Un panneau Stop sur chaque sortie.", "Une bande d'arrêt d'urgence.", "La ligne au sol et le Cédez le passage sont les indices cités pour l'entrée d'un giratoire."),
        (1, "Giratoire", 40, "Comment faut-il circuler à l'intérieur de l'anneau d'un giratoire ?", "À basse vitesse en utilisant rigoureusement les clignotants.", "À vitesse maximale sans clignotant.", "En s'arrêtant sur l'anneau pour choisir la sortie.", "Le document recommande une basse vitesse et l'usage des clignotants dans l'anneau."),
        (1, "Giratoire", 40, "Pourquoi regarder aussi les autres usagers en préparant sa sortie du giratoire ?", "Pour anticiper leurs déplacements et annoncer sa direction.", "Pour éviter de respecter le Cédez le passage.", "Pour pouvoir s'arrêter sur l'anneau.", "Le document demande d'annoncer sa direction et de surveiller la sortie ainsi que les autres usagers."),
    ],
    "DOC_03": [
        (0, "Vitesse", None, "De quelles deux parties se compose la distance d'arrêt ?", "Distance de réaction et distance de freinage.", "Distance de dépassement et distance latérale.", "Longueur du véhicule et largeur de la chaussée.", "La distance d'arrêt comprend la réaction puis le freinage."),
        (0, "Vitesse", 2, "Quelle distance d'arrêt approximative le document donne-t-il à 50 km/h ?", "Environ 28 mètres.", "Environ 5 mètres.", "Plus de 100 mètres.", "La source indique environ 28 mètres pour un arrêt complet à 50 km/h."),
        (0, "Vitesse", 5, "Quelle distance d'arrêt le document indique-t-il à 90 km/h ?", "Plus de 70 mètres.", "Moins de 10 mètres.", "Exactement 28 mètres.", "La distance d'arrêt dépasse 70 mètres à 90 km/h selon la source."),
        (0, "Vitesse", None, "Que devient la distance d'arrêt lorsque la vitesse augmente ?", "Elle augmente fortement.", "Elle reste constante.", "Elle diminue automatiquement.", "L'augmentation de vitesse allonge la distance de réaction et de freinage."),
        (1, "Vitesse", None, "Quel réflexe aide à limiter les risques quand la route ou le trafic se compliquent ?", "Adapter sa vitesse aux conditions de conduite.", "Maintenir toujours la vitesse maximale affichée.", "Réduire la distance de sécurité.", "La conduite responsable demande d'ajuster la vitesse à la situation réelle."),
    ],
    "DOC_04": [
        (0, "Réaction", None, "À 90 km/h, environ quelle distance parcourt-on pendant une seconde de réaction ?", "25 mètres.", "2 mètres.", "70 mètres.", "La source indique environ 25 mètres avant même de commencer à freiner."),
        (0, "Réaction", None, "À 130 km/h, une seconde de réaction représente environ quelle distance ?", "Plus de 36 mètres.", "10 mètres.", "25 centimètres.", "La source indique plus de 36 mètres parcourus en une seconde à 130 km/h."),
        (0, "Freinage", 2, "Sur route sèche, quelle distance de freinage approximative est citée à 50 km/h ?", "Environ 27 mètres.", "Environ 3 mètres.", "Environ 120 mètres.", "La source donne environ 27 mètres de freinage à 50 km/h sur route sèche."),
        (0, "Freinage", None, "Quelle distance de freinage approximative est citée à 100 km/h sur route sèche ?", "Environ 70 mètres.", "Environ 7 mètres.", "Environ 27 centimètres.", "La source indique environ 70 mètres de freinage à 100 km/h."),
        (0, "Pluie", None, "Que peut devenir la distance de freinage sur une route mouillée ou glissante ?", "Elle peut être multipliée par deux ou trois.", "Elle est toujours divisée par deux.", "Elle ne dépend plus de la vitesse.", "La source signale un allongement pouvant atteindre deux ou trois fois la distance sur route sèche."),
    ],
    "DOC_05": [
        (0, "Dépassement", 9, "Que vérifier avant de changer de voie pour dépasser sur autoroute ?", "Les rétroviseurs, les angles morts et les véhicules arrivant derrière.", "Uniquement le véhicule devant soi.", "Seulement la couleur du marquage au sol.", "Le dépassement doit être préparé en vérifiant miroirs, angles morts et vitesse des véhicules derrière."),
        (0, "Dépassement", 9, "Pourquoi un déboîtement soudain sur autoroute est-il dangereux ?", "Il peut surprendre un véhicule arrivant vite et provoquer un accident en chaîne.", "Il réduit toujours la distance de freinage.", "Il donne automatiquement la priorité.", "À vitesse élevée, un véhicule arrivant derrière peut être surpris par un changement brusque de voie."),
        (1, "Dépassement", 9, "Quand faut-il actionner le clignotant pour un dépassement ?", "Suffisamment tôt avant la manœuvre.", "Uniquement après avoir changé de voie.", "Jamais si la voie semble libre.", "Le document recommande de signaler la manœuvre suffisamment tôt."),
        (1, "Dépassement", 9, "Quand revenir progressivement sur sa voie après un dépassement ?", "Quand le véhicule dépassé est clairement visible dans le rétroviseur intérieur.", "Dès que l'avant de sa voiture dépasse l'autre véhicule.", "Avant d'avoir terminé le dépassement.", "Le retour doit attendre que le véhicule dépassé soit clairement visible dans le rétroviseur intérieur."),
        (1, "Dépassement", 9, "Pourquoi conserver une distance de sécurité avant, pendant et après un dépassement ?", "Pour garder une marge de réaction en cas d'imprévu.", "Pour pouvoir freiner plus tard sans risque.", "Pour empêcher les autres véhicules de circuler.", "La distance de sécurité maintient une marge de réaction autour de la manœuvre."),
    ],
    "DOC_06": [
        (0, "Cyclistes", None, "Quel écart latéral minimal laisser en doublant un cycliste en ville ?", "Au moins 1 mètre.", "10 centimètres.", "Aucun si l'on klaxonne.", "La source indique au moins 1 mètre en ville."),
        (0, "Cyclistes", None, "Quel écart latéral minimal laisser en doublant un cycliste hors agglomération ?", "Au moins 1,5 mètre.", "20 centimètres.", "La largeur d'un rétroviseur.", "La source indique au moins 1,5 mètre hors agglomération."),
        (0, "Dépassement", 9, "Quel signal annoncer avant de déboîter pour dépasser ?", "Le clignotant gauche.", "Les feux de détresse.", "Aucun signal.", "Après les contrôles, la source recommande d'activer le clignotant gauche avant de déboîter."),
        (0, "Dépassement", 9, "Où le document interdit-il de doubler ?", "Dans une zone de travaux.", "Sur une voie libre avec bonne visibilité.", "Sur une route droite sans interdiction.", "Le document cite notamment les zones de travaux parmi les lieux interdits au dépassement."),
        (1, "Dépassement", 9, "Quelle situation doit dissuader de doubler selon le document ?", "Une mauvaise visibilité.", "Une chaussée sèche et dégagée.", "Une distance de sécurité suffisante.", "Une mauvaise visibilité rend le dépassement dangereux et peut conduire à une collision."),
    ],
    "DOC_07": [
        (0, "Piétons", 27, "À quoi servent les passages pour piétons ?", "À offrir des espaces de traversée plus sûrs.", "À permettre aux voitures d'accélérer.", "À remplacer tous les feux de circulation.", "Les passages sont conçus pour protéger les piétons durant la traversée."),
        (0, "Piétons", 27, "Que doit faire un conducteur lorsqu'un piéton traverse sur un passage dédié ?", "Lui céder le passage.", "Le contourner sans ralentir.", "Klaxonner pour le faire courir.", "La source rappelle l'attente de priorité des piétons sur les passages dédiés."),
        (1, "Piétons", 27, "Que signifie le feu rouge pour un piéton qui veut traverser ?", "Il doit s'arrêter.", "Il doit traverser immédiatement.", "Il peut ignorer la circulation.", "Le document indique que le feu rouge impose l'arrêt du piéton."),
        (1, "Piétons", 27, "Que doit vérifier un piéton avant de traverser ?", "Que la route est dégagée.", "Que les voitures accélèrent.", "Que le passage est le plus court possible, même hors passage.", "Le document demande de traverser aux passages dédiés après s'être assuré que la route est dégagée."),
        (1, "Piétons", 27, "Pourquoi respecter les signaux de circulation lors d'une traversée ?", "Pour aider les autres usagers à anticiper les mouvements.", "Pour annuler toute obligation de regarder la route.", "Pour donner la priorité à toutes les voitures.", "Les signaux réduisent la confusion et facilitent l'anticipation entre usagers."),
    ],
    "DOC_08": [
        (0, "Piétons", 27, "Pourquoi la vitesse élevée réduit-elle la sécurité des piétons en ville ?", "Elle laisse moins de temps pour détecter un danger et allonge l'arrêt.", "Elle améliore toujours la visibilité du conducteur.", "Elle réduit l'énergie d'un choc.", "Avec la vitesse, le temps de réaction disponible diminue et la distance d'arrêt augmente."),
        (0, "Piétons", 27, "Que devient le champ visuel du conducteur quand sa vitesse augmente ?", "Il se rétrécit.", "Il s'élargit automatiquement.", "Il reste identique dans tous les cas.", "Le document relie la hausse de vitesse à une réduction du champ de vision."),
        (0, "Piétons", 27, "Pourquoi un choc à vitesse élevée est-il plus grave pour un piéton ?", "L'énergie dégagée lors du choc augmente avec la vitesse.", "La vitesse protège les usagers vulnérables.", "L'énergie du choc disparaît au freinage.", "Une vitesse plus élevée accroît l'énergie du choc et le risque de blessures graves."),
        (1, "Piétons", 27, "Que faire à l'approche d'un passage pour piétons en ville ?", "Ralentir et se tenir prêt à s'arrêter.", "Accélérer pour passer avant les piétons.", "Dépasser le véhicule qui ralentit devant soi.", "La source recommande de réduire sa vitesse et de pouvoir s'arrêter à l'approche d'un passage."),
        (1, "Piétons", 27, "Quel comportement doit être évité en approchant d'un passage pour piétons ?", "Dépasser un autre véhicule à proximité du passage.", "Rester prêt à s'arrêter.", "Céder la priorité au piéton.", "Le document déconseille de dépasser à l'approche des passages piétons."),
    ],
    "DOC_09": [
        (0, "Téléphone", None, "Pourquoi une conversation téléphonique au volant ralentit-elle la réaction ?", "Elle détourne l'attention de ce qui se passe sur la route.", "Elle augmente automatiquement la vigilance.", "Elle diminue la distance d'arrêt du véhicule.", "La concentration sur la conversation réduit l'attention disponible pour les imprévus."),
        (0, "Téléphone", None, "Quel usage du smartphone est présenté comme dangereux au volant ?", "Lire un SMS.", "Regarder la route.", "Vérifier ses rétroviseurs.", "Le document cite les SMS et les appels comme sources de distraction au volant."),
        (0, "Téléphone", None, "Pourquoi le téléphone accroît-il le risque d'accident ?", "Il allonge le temps de réaction face à un imprévu.", "Il rend les pneus plus adhérents.", "Il supprime la fatigue.", "Une attention détournée retarde la réponse du conducteur à un danger."),
        (1, "Téléphone", None, "Quelle précaution prendre si un appel doit vraiment être passé ?", "Faire une pause avant d'appeler.", "Appeler en dépassant un véhicule.", "Lire son écran à faible vitesse.", "La source invite à s'arrêter et à faire une pause pour téléphoner."),
        (1, "Téléphone", None, "Quels sens le document demande-t-il de garder concentrés sur la route ?", "Les yeux et les oreilles.", "Uniquement l'odorat.", "Uniquement le toucher.", "La source souligne que les informations nécessaires au conducteur passent par les yeux et les oreilles."),
    ],
    "DOC_10": [
        (0, "Ceinture", None, "Pourquoi attacher sa ceinture même pour un trajet court ?", "Pour réduire le risque de blessures graves en cas d'accident.", "Uniquement pour éviter une amende.", "Pour remplacer la prudence au volant.", "La source présente la ceinture comme une protection à porter en toutes circonstances."),
        (0, "Ceinture", None, "Le port de la ceinture doit-il dépendre de la présence d'un contrôle routier ?", "Non, la sécurité doit être la raison principale.", "Oui, uniquement près d'un contrôle.", "Oui, sauf la nuit.", "La source souligne que la peur d'être verbalisé ne doit pas être le seul motif."),
        (1, "Enfants", None, "Comment installer un jeune enfant en voiture selon la source ?", "Dans un siège homologué adapté à son âge et à son poids.", "Sans dispositif s'il est accompagné d'un adulte.", "Sur les genoux du conducteur.", "La source recommande un siège auto adapté et correctement fixé, de préférence à l'arrière."),
        (1, "Ceinture", None, "Qui doit aussi veiller au comportement des passagers concernant la ceinture ?", "Le conducteur.", "Uniquement le piéton le plus proche.", "Seulement le fabricant du véhicule.", "La source indique que le conducteur est responsable de ses passagers sur ce point."),
        (1, "Ceinture", None, "Les exceptions à l'obligation de rouler attaché sont-elles fréquentes selon la source ?", "Non, elles sont très rares.", "Oui, elles concernent presque tous les trajets urbains.", "Oui, chaque conducteur choisit librement.", "Le document décrit seulement de rares exceptions professionnelles ou médicales."),
    ],
}


def main() -> None:
    inventory = {row["doc_id"]: row for row in csv.DictReader((CORPUS / "inventory_marwan.csv").open(encoding="utf-8", newline=""))}
    assert set(ITEMS) == set(inventory) and all(len(items) == 5 for items in ITEMS.values())
    output = []
    for doc_id, items in sorted(ITEMS.items()):
        document = inventory[doc_id]
        local_file = CORPUS / document["local_file"]
        headings = [line[3:].strip() for line in local_file.read_text(encoding="utf-8").splitlines() if line.startswith("## ")]
        assert len(headings) == 2
        for number, (section, theme, gtsrb_id, question, correct, wrong1, wrong2, explanation) in enumerate(items, 1):
            assert section in (0, 1)
            choices = [correct, wrong1, wrong2]
            random.Random(int(doc_id[-2:]) * 10 + number).shuffle(choices)
            output.append({
                "id": f"M_Q{len(output) + 1:03d}",
                "theme": theme,
                "gtsrb_id": gtsrb_id,
                "question": question,
                "choices": choices,
                "answer": correct,
                "explanation": explanation,
                "source_doc": document["title"],
                "source_date": document["publication_date"],
                "source_ref": headings[section],
                "source_url": document["url"],
                "author": "Marwan (AI-assisted draft)",
                "reviewed_by": ["AI source check", "AI answer check"],
            })
    assert len(output) == 50 and len({item["question"] for item in output}) == 50
    assert all(item["answer"] in item["choices"] and len(set(item["choices"])) == 3 for item in output)
    OUTPUT.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in output), encoding="utf-8")
    print(OUTPUT)
    print("50 items; 5 per document; answers at positions:", Counter(item["choices"].index(item["answer"]) for item in output))


if __name__ == "__main__":
    main()
