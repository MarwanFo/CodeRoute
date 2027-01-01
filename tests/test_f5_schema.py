"""Focused F5 checks for missing signs, uncertain routes, and schema repair."""

from src.nlp.f5_schema import canonicalize_json, sign_from_input


def test_no_sign_is_not_inferred_from_scene() -> None:
    assert sign_from_input("Aucun panneau n'est visible dans cette zone de travaux avec des piétons.") is None


def test_explicit_speed_and_unknown_sign() -> None:
    assert sign_from_input("Je vois un panneau 40 km/h près du rond-point.") == "Limitation à 40 km/h"
    assert sign_from_input("Un panneau triangulaire illisible apparaît.") is None


def test_route_synonym_is_canonicalized() -> None:
    raw = '{"panneau":"80", "situation":"brume", "type_de_route":"route nationale", "question":"Quelle vitesse ?"}'
    result = canonicalize_json(raw, "Un panneau 80 apparaît sur la route nationale.")
    assert result == {
        "panneau": "Limitation à 80 km/h",
        "situation": "brume",
        "type_de_route": "hors_agglomeration",
        "question": "Quelle vitesse ?",
    }


def test_invalid_json_does_not_get_a_fake_valid_result() -> None:
    assert canonicalize_json("not json", "Panneau stop") is None


def test_missing_route_uses_explicit_context() -> None:
    raw = '{"panneau":"STOP", "situation":"intersection vide", "question":"Dois-je m\'arrêter ?"}'
    result = canonicalize_json(raw, "Je vois un STOP à une intersection vide. Dois-je m'arrêter ?")
    assert result is not None
    assert result["panneau"] == "Stop"
    assert result["type_de_route"] == "intersection"
