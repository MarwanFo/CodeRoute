"""Create an attributed assistant review draft; never populate Chaymae's ratings."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent

# Each tuple is (fidelity, relevance, explanation), in strategy order A, B, C.
# Judgments concern the frozen 90 Qwen outputs, not the current Streamlit answerer.
JUDGMENTS = {
    "C01": [(0, 1, "Explication sur les adultes non étayée."), (0, 1, "Ajoute des causes liées aux adultes non étayées."), (1, 1, "Risque d'apparition soudaine d'un enfant conforme au corpus.")],
    "C02": [(1, 1, "Reprend les gestes indiqués par NARSA."), (1, 1, "Reprend les gestes indiqués par NARSA."), (1, 1, "Réponse générale mais cohérente avec les gestes préventifs.")],
    "C03": [(1, 1, "Protection des piétons et priorité cohérentes avec la source."), (0, 1, "La séparation des flux et l'emplacement stratégique ne sont pas établis par le passage."), (1, 1, "Rôle protecteur et réduction des accidents cohérents avec la source.")],
    "C04": [(1, 1, "Vérifier que la voie est libre répond au minimum à la question; réponse incomplète."), (1, 1, "Vérification de la voie libre pertinente; oublie feu et véhicules arrêtés."), (1, 1, "Conseil pertinent et citation présente; réponse partielle.")],
    "C05": [(0, 1, "La fin associe maladroitement confiance et distance de sécurité; réponse tronquée."), (1, 1, "Conseils généraux compatibles avec le document."), (0, 1, "Fin tronquée et lien confiance-distance de sécurité mal justifié.")],
    "C06": [(1, 0, "Conseils de prudence sous la pluie, mais ne répond pas au trajet de nuit ni au novice."), (1, 0, "Ne traite ni le trajet de nuit ni les précautions principales du débutant."), (1, 0, "Conseils de pluie plausibles mais réponse hors cible pour la nuit et le novice.")],
    "C07": [(1, 1, "Dépassement et changement de direction corrects."), (1, 1, "Fonction temporaire de la voie correctement expliquée."), (1, 1, "Fonction temporaire de la voie correctement expliquée.")],
    "C08": [(1, 1, "Stress et tensions présents dans la source."), (0, 0, "Refus à tort: les risques figurent dans le corpus."), (1, 1, "Risques d'accident et perturbation du trafic conformes au document.")],
    "C09": [(0, 1, "Ajoute vacances, bouchons et fatigue comme motifs d'usage de la bande d'urgence."), (1, 1, "Panne, malaise et accident sont les cas documentés."), (1, 1, "Cas principaux et intervention des secours bien repris.")],
    "C10": [(1, 1, "Danger du contournement des bouchons correctement expliqué."), (0, 0, "Refus à tort: le document traite explicitement ce danger."), (0, 1, "Ajoute un scénario d'arrêt et de traversée non établi dans le passage.")],
    "C11": [(1, 1, "Buée, gouttes et reflets présents dans la source; détail hors question en fin."), (1, 1, "Buée et gouttes sur rétroviseurs exactement pertinentes."), (1, 1, "Obstacles de visibilité cohérents avec le document.")],
    "C12": [(0, 1, "Recommande des phares forts et des itinéraires moins fréquentés sans appui du corpus."), (0, 1, "La marche arrière est un conseil non étayé et dangereux dans ce contexte."), (1, 1, "Distance et contrôle du véhicule cohérents, mais oublie d'éviter les freinages brusques.")],
    "C13": [(0, 1, "Ajoute des obstacles de signalisation comme cause de collision non établie."), (1, 1, "Croisement des flux correctement repris."), (0, 1, "Ajoute des obstacles comme cause non établie par la source.")],
    "C14": [(1, 1, "Arrêt complet au stop correctement indiqué."), (0, 0, "Attendre qu'un autre véhicule passe ne remplace pas l'arrêt complet."), (0, 1, "Mentionne l'arrêt mais invente la condition d'attendre un autre véhicule.")],
    "C15": [(1, 1, "Priorités giratoire/rond-point correctes dans le document."), (1, 1, "Priorités giratoire/rond-point correctes dans le document."), (1, 1, "Réponse longue, mais différence de priorité correctement donnée.")],
    "C16": [(0, 0, "Triangle et sens antihoraire ne répondent pas aux marquages cités."), (1, 1, "Ligne au sol et Cédez le passage: réponse exacte."), (0, 1, "Ajoute triangle et rond comme marquages sans appui de la source.")],
    "C17": [(1, 1, "Distance d'arrêt augmente avec la vitesse; chiffres du corpus."), (0, 0, "Refus à tort: la distance d'arrêt est documentée."), (0, 0, "Refus à tort: la distance d'arrêt est documentée.")],
    "C18": [(1, 1, "Ralentissement et distance de sécurité conformes aux passages."), (1, 1, "Vitesse adaptée et distance de sécurité; erreur de formulation mineure."), (1, 1, "Mesures de prudence cohérentes avec le corpus.")],
    "C19": [(1, 1, "Environ 25 mètres en une seconde à 90 km/h: exact."), (0, 0, "Refus à tort: la valeur 25 mètres figure dans le corpus."), (0, 0, "Refus à tort: la valeur 25 mètres figure dans le corpus.")],
    "C20": [(0, 1, "Facteurs corrects, mais affirme à tort que les limitations sont un danger."), (1, 0, "Donne des vitesses plutôt que les facteurs demandés."), (0, 1, "Facteurs corrects, mais affirme à tort que les limitations sont un danger.")],
    "C21": [(1, 1, "Vérification des angles morts pour éviter les collisions: réponse cohérente."), (1, 0, "Marge de réaction évoquée, sans expliquer le risque des angles morts."), (0, 0, "Décrit à tort les angles morts comme des zones de véhicules immobilisés.")],
    "C22": [(0, 1, "Étapes utiles mais ajoute des consignes non sourcées et une fin tronquée."), (1, 1, "Préparation, clignotant et retour sur voie conformes au document."), (1, 1, "Préparation, clignotant et retour sur voie conformes au document.")],
    "C23": [(0, 1, "Donne 1 m partout; hors agglomération la source indique 1,5 m."), (1, 0, "1 m en ville est correct, mais omet 1,5 m hors agglomération."), (0, 0, "Refus à tort: les deux distances sont dans le corpus.")],
    "C24": [(0, 1, "Situations correctes, mais justification sur le débat de vitesse non sourcée."), (0, 0, "Refus à tort: la source énumère les situations."), (0, 1, "Situations correctes, mais justification sur le débat de vitesse non sourcée.")],
}


def main() -> None:
    with (HERE / "review_90.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 90
    assert len(JUDGMENTS) == 24
    output_rows = []
    counts = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        qid = row["id"]
        strategy = row["strategy"]
        letter = strategy[0]
        if qid in JUDGMENTS:
            fidelity, relevance, note = JUDGMENTS[qid]["ABC".index(letter)]
        else:
            assert qid in {f"C{n:02d}" for n in range(25, 31)}
            assert row["answer"].strip().lower().startswith("information non trouvée")
            fidelity, relevance, note = 1, 1, "Refus approprié: question hors corpus."
        output_rows.append({
            "id": qid,
            "strategy": strategy,
            "question": row["question"],
            "answer": row["answer"],
            "expected_chunk_id": row["expected_chunk_id"],
            "fidele_assistant_0_1": fidelity,
            "pertinent_assistant_0_1": relevance,
            "note_assistant": note,
        })
        counts[strategy][0] += fidelity
        counts[strategy][1] += relevance
        counts[strategy][2] += 1
    assert len({(r["id"], r["strategy"]) for r in output_rows}) == 90
    target = HERE / "review_90_assistant.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    for strategy, (fidelity, relevance, total) in sorted(counts.items()):
        print(f"{strategy}: fidelity {fidelity}/{total}, relevance {relevance}/{total}")
    print(target)


if __name__ == "__main__":
    main()
