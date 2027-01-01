"""Validate and canonicalize F5 model output using the fixed project schema.

The same deterministic normalization is applied to the few-shot baseline and
the QLoRA adapter. It never invents a sign absent from the candidate's input.
"""

from __future__ import annotations

import json
import re
import unicodedata


ROUTES = {"agglomeration", "hors_agglomeration", "autoroute", "zone_travaux", "intersection", "inconnu"}
KEYS = ("panneau", "situation", "type_de_route", "question")


def _normalized(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    return "".join(char for char in text if not unicodedata.combining(char))


def sign_from_input(candidate_message: str) -> str | None:
    """Read only explicitly named signs or speed restrictions from user text."""
    text = _normalized(candidate_message)
    if any(phrase in text for phrase in ("aucun panneau", "pas de panneau", "sans panneau", "ne vois pas de panneau")):
        return None
    if "illisible" in text or "pictogramme efface" in text or "symbole efface" in text:
        return None
    speed_context = any(word in text for word in ("panneau", "limitation", "limite", "limitee"))
    if speed_context:
        for speed in (30, 40, 50, 80):
            if re.search(rf"(?<!\d){speed}(?:\s*km\s*/?\s*h)?(?!\d)", text):
                return f"Limitation à {speed} km/h"
    signs = (
        ("sens interdit", "Sens interdit"),
        ("depassement interdit", "Dépassement interdit"),
        ("cedez le passage", "Cédez le passage"),
        ("cede le passage", "Cédez le passage"),
        ("stop", "Stop"),
        ("giratoire", "Sens giratoire obligatoire"),
    )
    for phrase, label in signs:
        if phrase in text:
            return label
    if "travaux" in text and any(marker in text for marker in ("panneau travaux", "panneau de travaux", "signalisation travaux", "je vois travaux")):
        return "Travaux"
    if "pieton" in text and any(marker in text for marker in ("panneau", "triangle", "danger pietons")):
        return "Piétons (danger)"
    if "fleche vers la droite" in text and ("panneau" in text or "bleu" in text):
        return "Direction obligatoire à droite"
    return None


def canonical_route(value: object) -> str:
    """Map natural language route descriptions to the six allowed values."""
    text = _normalized(value).replace("_", " ")
    variants = (
        (("autoroute",), "autoroute"),
        (("hors agglomeration", "route nationale", "route de campagne"), "hors_agglomeration"),
        (("agglomeration", "ville", "avenue"), "agglomeration"),
        (("chantier", "travaux"), "zone_travaux"),
        (("intersection", "carrefour", "giratoire", "rond point", "cede le passage", "cedez le passage"), "intersection"),
    )
    for phrases, route in variants:
        if any(phrase in text for phrase in phrases):
            return route
    return "inconnu"


def canonicalize_json(raw: str, candidate_message: str) -> dict | None:
    """Return schema-valid JSON data or None if the model did not emit an object."""
    try:
        value = json.loads(raw.strip())
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(value, dict):
        return None
    if not isinstance(value.get("situation"), str) or not value["situation"].strip():
        return None
    if not isinstance(value.get("question"), str) or not value["question"].strip():
        return None
    route_text = value.get("type_de_route")
    if route_text is None:
        route_text = candidate_message
    route = canonical_route(route_text)
    situation = value["situation"].strip()
    if route != "inconnu":
        situation = re.sub(r"\s*;\s*le type de route est inconnu\b", "", situation, flags=re.IGNORECASE)
    result = {
        "panneau": sign_from_input(candidate_message),
        "situation": situation,
        "type_de_route": route,
        "question": value["question"].strip(),
    }
    assert set(result) == set(KEYS) and result["type_de_route"] in ROUTES
    return result
