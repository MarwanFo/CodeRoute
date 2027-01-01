"""Build 50 source-linked QCM from Chaymae's ten NARSA corpus documents."""

from __future__ import annotations

import json
import re
from pathlib import Path


# Five questions per document. Answer is always one of three options; options rotate below.
QUESTIONS = {
    11: [
        ("Pourquoi ralentir près d'une école ?", "Pour mieux détecter et anticiper un enfant qui surgit.", "Pour suivre le véhicule précédent de plus près.", "Pour éviter de regarder les passages piétons."),
        ("Quand la fréquentation augmente-t-elle près des écoles ?", "Aux heures d'entrée et de sortie des classes.", "Uniquement la nuit.", "Seulement pendant les vacances."),
        ("Quel stationnement faut-il éviter aux abords d'une école ?", "Celui qui masque la visibilité des enfants.", "Celui qui laisse voir les passages piétons.", "Tout arrêt sur un parking autorisé."),
        ("Quelle distraction éviter en passant devant une école ?", "L'utilisation du téléphone au volant.", "La surveillance de la chaussée.", "L'observation des zones de traversée."),
        ("Pourquoi garder une distance de sécurité près d'une école ?", "Pour pouvoir s'arrêter si un enfant apparaît.", "Pour pouvoir accélérer sans regarder.", "Pour réduire l'attention portée aux piétons."),
    ],
    12: [
        ("Que faire quand un piéton manifeste l'intention de traverser sur un passage ?", "S'arrêter et lui céder la priorité.", "Accélérer avant qu'il traverse.", "Klaxonner et conserver sa vitesse."),
        ("Quel est le rôle d'un passage piéton ?", "Offrir un espace de traversée plus sûr.", "Réserver une voie aux voitures.", "Autoriser le stationnement devant les piétons."),
        ("Que doit faire un piéton avant de traverser ?", "Regarder à gauche et à droite et rester attentif.", "Regarder seulement son téléphone.", "Traverser sans vérifier la circulation."),
        ("Quel comportement est recommandé en zone dense près des passages ?", "Ralentir et limiter l'usage du klaxon.", "Accélérer pour libérer la voie.", "Ignorer les piétons qui attendent."),
        ("Pourquoi le respect du passage renforce-t-il la sécurité ?", "Il rend la traversée plus prévisible pour tous.", "Il supprime le besoin de regarder.", "Il donne toujours priorité aux véhicules."),
    ],
    13: [
        ("Quelle conduite aide un débutant à construire sa confiance ?", "Une conduite calme avec anticipation.", "Des dépassements risqués.", "Des changements de voie fréquents."),
        ("Quelle voie est conseillée au novice pendant sa première phase de conduite ?", "Principalement la voie de droite.", "Toujours la voie de gauche.", "La bande d'arrêt d'urgence."),
        ("Pourquoi garder une distance de sécurité en débutant ?", "Pour réagir aux arrêts brusques.", "Pour raccourcir le temps de réaction.", "Pour éviter de surveiller la route."),
        ("Quel contrôle technique est utile au conducteur débutant ?", "Vérifier pneus, freins et feux.", "Contrôler seulement l'autoradio.", "Éviter tout entretien du véhicule."),
        ("Quel contexte choisir pour acquérir progressivement de l'expérience ?", "Des horaires et itinéraires moins fréquentés.", "Uniquement les situations les plus complexes.", "La conduite distraite de nuit."),
    ],
    14: [
        ("À quoi sert principalement la voie de gauche ?", "Au dépassement ou à la préparation d'un changement de direction.", "À circuler en permanence sans justification.", "À stationner pendant les embouteillages."),
        ("Après un dépassement par la gauche, que faut-il faire ?", "Revenir sur la voie de droite dès que possible.", "Rester sur la voie de gauche sans raison.", "S'arrêter au milieu de la chaussée."),
        ("Quel effet peut avoir l'occupation injustifiée de la voie de gauche ?", "Former des files et gêner la fluidité.", "Supprimer toutes les collisions.", "Rendre les distances de sécurité inutiles."),
        ("Quel comportement dangereux peut résulter d'une voie de gauche monopolisée ?", "Des dépassements par la droite.", "Le respect accru des distances.", "La disparition des changements brusques."),
        ("Que faut-il faire avant de changer de voie ?", "Signaler clairement son changement de direction.", "Changer brusquement sans indiquer.", "Se rapprocher au maximum du véhicule devant."),
    ],
    15: [
        ("À quoi la bande d'arrêt d'urgence est-elle réservée ?", "Aux urgences comme panne, accident ou malaise.", "Au dépassement ordinaire.", "À contourner les embouteillages."),
        ("Quel véhicule peut devoir emprunter la bande d'urgence ?", "Une ambulance ou un véhicule d'intervention.", "Tout automobiliste pressé.", "Un véhicule en dépassement normal."),
        ("Que faire lors d'un arrêt d'urgence sur cette bande ?", "Activer les feux de détresse et se mettre en sécurité.", "Éteindre tous les feux et rester sur la chaussée.", "Repartir en dépassant par la droite."),
        ("Pourquoi ne pas rouler sur la bande d'arrêt d'urgence ?", "Un véhicule en panne ou des secours peuvent s'y trouver.", "Elle est toujours vide et sécurisée.", "Elle remplace la voie de droite."),
        ("Où les passagers doivent-ils attendre après un arrêt d'urgence ?", "À l'écart de la chaussée dans un endroit sûr.", "À côté des voies de circulation.", "Au milieu de la bande d'urgence."),
    ],
    16: [
        ("Comment adapter sa conduite sous la pluie ?", "Ralentir et augmenter la distance de sécurité.", "Garder la même distance et accélérer.", "Freiner brusquement dans les virages."),
        ("Quel phénomène réduit l'adhérence sur une chaussée mouillée ?", "L'accumulation d'eau sous les pneus.", "Un pare-brise propre.", "Des pneus vérifiés."),
        ("Quel entretien aide à conduire sous la pluie ?", "Vérifier pneus, freins et essuie-glaces.", "Éteindre l'éclairage.", "Ignorer la pression des pneus."),
        ("Quel type de manoeuvre faut-il éviter sur route mouillée ?", "Les freinages brusques et manoeuvres soudaines.", "Un changement de direction signalé à temps.", "Une vitesse adaptée à la chaussée."),
        ("Pourquoi redoubler d'attention près des piétons sous la pluie ?", "Ils peuvent être moins visibles, surtout de nuit.", "Ils sont toujours plus visibles.", "La pluie supprime les angles morts."),
    ],
    17: [
        ("Quel est le principal effet du brouillard sur la route ?", "Une forte réduction de la visibilité.", "Une meilleure perception des distances.", "Une adhérence toujours supérieure."),
        ("Comment adapter vitesse et distance dans le brouillard ?", "Ralentir et augmenter la distance de sécurité.", "Accélérer et suivre de plus près.", "Multiplier les dépassements."),
        ("Quels feux sont déconseillés dans le brouillard ?", "Les feux de route, qui se réfléchissent sur la brume.", "Les feux antibrouillard adaptés.", "Les feux qui rendent le véhicule visible."),
        ("Que faire si le brouillard rend la conduite impraticable ?", "S'arrêter dans un lieu sûr et attendre une amélioration.", "Continuer rapidement sans visibilité.", "Dépasser pour sortir du brouillard."),
        ("Quel équipement aide à garder le pare-brise clair dans le brouillard ?", "Le système de dégivrage.", "L'autoradio à volume élevé.", "Le téléphone tenu en main."),
    ],
    18: [
        ("Quel effet la vitesse a-t-elle sur la distance de freinage ?", "Elle l'allonge quand la vitesse augmente.", "Elle la réduit toujours.", "Elle n'a aucun effet."),
        ("Que devient le champ visuel quand la vitesse augmente fortement ?", "Il se rétrécit.", "Il s'élargit sans limite.", "Il reste exactement identique."),
        ("Quelle distance de freinage approximative le document donne-t-il à 50 km/h sur route sèche ?", "Environ 25 mètres.", "Environ 100 mètres.", "Environ 1 mètre."),
        ("Quelle distance de freinage approximative le document donne-t-il à 100 km/h sur route sèche ?", "Environ 100 mètres.", "Environ 25 mètres.", "Environ 2 mètres."),
        ("Quel autre effet d'une vitesse excessive est cité ?", "Une hausse du stress et une baisse de concentration.", "Une disparition du temps de réaction.", "Une sécurité garantie pour les jeunes."),
    ],
    19: [
        ("Quel appareil détourne l'attention quand on l'utilise au volant ?", "Le téléphone mobile.", "Le rétroviseur.", "Le clignotant."),
        ("Comment choisir sa vitesse selon la prévention citée ?", "Une vitesse raisonnable permettant de freiner et s'arrêter.", "La vitesse maximale à tout moment.", "Une vitesse choisie sans tenir compte des conditions."),
        ("Quel risque est associé à l'alcool au volant ?", "Un risque accru d'accident mortel.", "Une meilleure vigilance.", "Une réduction certaine du temps de réaction."),
        ("Que faut-il faire lors d'un changement de direction ?", "Le signaler et garder une distance suffisante.", "Oublier le clignotant.", "Suivre le véhicule précédent de très près."),
        ("Quel facteur de risque peut toucher les familles sur la route des vacances ?", "La fatigue.", "L'utilisation correcte des clignotants.", "Le respect des distances de sécurité."),
    ],
    20: [
        ("Pourquoi garder plus d'espace devant un poids lourd ?", "Sa distance de freinage est plus longue.", "Il freine toujours plus vite qu'une voiture.", "Il n'a aucun angle mort."),
        ("Quel indice peut signaler que le chauffeur de camion ne vous voit pas ?", "Vous ne voyez pas son visage.", "Vous voyez tout le camion dans le rétroviseur.", "Il respecte une distance de sécurité."),
        ("Quand se rabattre après avoir dépassé un camion ?", "Quand on aperçoit le camion entier dans son rétroviseur.", "Dès que l'avant de la voiture dépasse sa cabine.", "Pendant qu'on est encore dans son angle mort."),
        ("Un camion signale à droite mais amorce un virage à gauche : que faire ?", "Ne pas le dépasser par la droite.", "Passer immédiatement à droite.", "Accélérer dans son angle mort."),
        ("Pourquoi éviter les pleins phares face à un poids lourd la nuit ?", "Ils peuvent éblouir dangereusement son conducteur.", "Ils réduisent la masse du camion.", "Ils raccourcissent sa distance de freinage."),
    ],
}


def build(corpus: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for number, rows in QUESTIONS.items():
            document = next(corpus.glob(f"narsa_{number}_*.md"))
            content = document.read_text(encoding="utf-8")
            title = content.splitlines()[0].removeprefix("# ").strip()
            source_date = re.search(r"Date : (\d{4}-\d{2}-\d{2})", content).group(1)
            source_url = re.search(r"Lien : (https?://\S+)", content).group(1)
            sections = [line.removeprefix("## ") for line in content.splitlines() if line.startswith("## ")]
            for offset, (question, answer, wrong_a, wrong_b) in enumerate(rows, 1):
                choices = [answer, wrong_a, wrong_b]
                shift = (number + offset) % 3
                choices = choices[shift:] + choices[:shift]
                item = {
                    "id": f"C_Q{(number - 11) * 5 + offset:03d}",
                    "theme": title,
                    "gtsrb_id": None,
                    "question": question,
                    "choices": choices,
                    "answer": answer,
                    "explanation": answer,
                    "source_doc": title,
                    "source_date": source_date,
                    "source_ref": sections[0],
                    "source_url": source_url,
                    "author": "Chaymae (AI-assisted draft)",
                    "reviewed_by": ["AI source check", "AI answer check"],
                }
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "data/rag_corpus/chaymae", root / "data/quiz/chaymae_50_s6.jsonl")
