"""LangGraph routing and tool chaining for Marwan's S7 work (F9-F11)."""

from __future__ import annotations

import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.audit import DEFAULT_AUDIT_DB, record_run
from src.nlp.f5_schema import canonical_route, sign_from_input


TOOL_NAMES = ("vision", "extraction", "rag", "progression", "quiz")
ToolCallable = Callable[[dict], dict]


class AgentState(TypedDict, total=False):
    request_id: str
    message: str
    image_bytes: bytes | None
    filename: str | None
    route_type: str | None
    seen_ids: list[str]
    intent: str
    plan: list[str]
    cursor: int
    results: dict[str, dict]
    trace: list[dict]
    tool_calls: int
    status: str
    response: str


@dataclass(frozen=True)
class AgentResult:
    request_id: str
    intent: str
    status: str
    response: str
    plan: list[str]
    trace: list[dict]
    results: dict[str, dict]

    @property
    def tool_calls(self) -> int:
        return len(self.trace)


def _normalized(message: str) -> str:
    value = unicodedata.normalize("NFKD", message.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def plan_request(message: str, *, has_image: bool, route_type: str | None = None) -> tuple[str, list[str], str | None]:
    """Return intent, ordered tool plan and an optional clarification question."""
    text = _normalized(message.strip())
    if not text and not has_image:
        return "clarification", [], "Quelle situation ou quel panneau souhaitez-vous étudier ?"

    wants_quiz = bool(re.search(r"\b(quiz|qcm)\b|\bteste[- ]moi\b|\bquestions? de revision\b|\bpose.{0,20}\bquestion\b", text))
    wants_progress = bool(re.search(r"\bprogression\b|\bmes erreurs\b|\bmes resultats\b|\bmon score\b", text))
    wants_rule = bool(re.search(r"\b(explique|expliquer|signifie|regle|pourquoi|comment|dois-je|peux-je)\b", text))

    # A quiz-only request must never launch image recognition, even if a file is attached.
    if wants_quiz and not wants_rule:
        return "quiz", ["progression", "quiz"], None
    if wants_progress and not wants_rule and not has_image:
        return "progression", ["progression"], None

    road = canonical_route(route_type or message)
    ambiguous = bool(re.search(
        r"\b(puis-je depasser|peux-je depasser|peut-on depasser|quelle vitesse|vitesse autorisee|vitesse maximale|"
        r"qui a la priorite|ai-je la priorite)\b", text
    ))
    if ambiguous and road == "inconnu" and sign_from_input(message) is None:
        return "clarification", [], (
            "Sur quel type de route êtes-vous : en agglomération, hors agglomération, "
            "sur autoroute, à une intersection ou en zone de travaux ?"
        )

    plan = (["vision"] if has_image else []) + ["extraction", "rag"]
    if wants_quiz:
        plan += ["progression", "quiz"]
    return ("panneau_regle_quiz" if wants_quiz else "regle"), plan, None


class AgentRunner:
    """Compiled LangGraph with explicit tool routing and a six-call ceiling."""

    def __init__(self, tools: dict[str, ToolCallable], *, max_tool_calls: int = 6,
                 audit_db: Path | None = DEFAULT_AUDIT_DB) -> None:
        if set(tools) != set(TOOL_NAMES):
            raise ValueError(f"Five tools required: {TOOL_NAMES}")
        if not 1 <= max_tool_calls <= 6:
            raise ValueError("Tool call ceiling must be between 1 and 6")
        self.tools = tools
        self.max_tool_calls = max_tool_calls
        self.audit_db = audit_db
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("route", self._route)
        graph.add_node("clarify", self._clarify)
        graph.add_node("compose", self._compose)
        for name in TOOL_NAMES:
            graph.add_node(name, self._tool_node(name))
        graph.add_edge(START, "route")
        destinations = {name: name for name in TOOL_NAMES}
        destinations.update(clarify="clarify", compose="compose")
        graph.add_conditional_edges("route", self._next, destinations)
        for name in TOOL_NAMES:
            graph.add_conditional_edges(name, self._next, destinations)
        graph.add_edge("clarify", END)
        graph.add_edge("compose", END)
        return graph.compile()

    @staticmethod
    def _route(state: AgentState) -> dict:
        intent, plan, question = plan_request(
            state["message"], has_image=bool(state.get("image_bytes")), route_type=state.get("route_type")
        )
        return {
            "intent": intent, "plan": plan, "cursor": 0, "tool_calls": 0,
            "results": {}, "trace": [],
            "status": "clarification" if question else "ready",
            "response": question or "",
        }

    @staticmethod
    def _next(state: AgentState) -> str:
        if state.get("status") == "clarification":
            return "clarify"
        if state.get("status") in {"tool_error", "uncertain", "limit"}:
            return "compose"
        cursor = state.get("cursor", 0)
        plan = state.get("plan", [])
        return plan[cursor] if cursor < len(plan) else "compose"

    @staticmethod
    def _clarify(state: AgentState) -> dict:
        return {"status": "clarification"}

    def _tool_node(self, name: str):
        def execute(state: AgentState) -> dict:
            calls = state.get("tool_calls", 0)
            if calls >= self.max_tool_calls:
                return {"status": "limit"}
            start = time.perf_counter()
            try:
                value = self.tools[name](state)
                if not isinstance(value, dict):
                    raise TypeError("Tool result must be a dict")
                status = "uncertain" if name == "vision" and value.get("doubt") else "ready"
                detail = {
                    "vision": "prédiction incertaine" if status == "uncertain" else "panneau analysé",
                    "extraction": "contexte structuré",
                    "rag": "source trouvée" if value.get("found") else "information non trouvée",
                    "progression": "historique consulté",
                    "quiz": "question sélectionnée",
                }[name]
            except Exception as exc:
                value = {"error": str(exc)}
                status = "tool_error"
                detail = type(exc).__name__
            event = {
                "tool": name, "status": status,
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "detail": detail,
            }
            return {
                "results": {**state.get("results", {}), name: value},
                "trace": [*state.get("trace", []), event],
                "tool_calls": calls + 1,
                "cursor": state.get("cursor", 0) + 1,
                "status": status,
            }
        return execute

    @staticmethod
    def _compose(state: AgentState) -> dict:
        results = state.get("results", {})
        status = state.get("status", "ready")
        if status == "uncertain":
            return {"response": results["vision"].get("message", "Recadrez le panneau avant de continuer."), "status": status}
        if status == "limit":
            return {"response": "Limite de six appels d'outils atteinte. Reformulez la demande.", "status": status}
        if status == "tool_error":
            failed = state["trace"][-1]["tool"]
            return {"response": f"L'outil {failed} est indisponible. Réessayez plus tard.", "status": status}

        lines: list[str] = []
        vision = results.get("vision")
        if vision:
            lines.append(f"Panneau reconnu : {vision['label']} ({vision['confidence']:.1%} de confiance).")
        rag = results.get("rag")
        if rag:
            lines.append(rag["answer_fr"])
        progress = results.get("progression")
        if progress:
            lines.append(f"Progression : {progress['total']} réponse(s) enregistrée(s), {progress['accuracy']:.0%} de réussite.")
        quiz = results.get("quiz")
        if quiz and quiz.get("question"):
            lines.append(f"Question de révision : {quiz['question']}")
        return {"response": "\n\n".join(lines) or "Aucun résultat disponible.", "status": "ok"}

    def run(self, message: str, *, image_bytes: bytes | None = None, filename: str | None = None,
            route_type: str | None = None, seen_ids: list[str] | None = None) -> AgentResult:
        request_id = uuid.uuid4().hex
        state = self.graph.invoke({
            "request_id": request_id, "message": message.strip(), "image_bytes": image_bytes,
            "filename": filename, "route_type": route_type, "seen_ids": seen_ids or [],
        })
        result = AgentResult(
            request_id=request_id, intent=state["intent"], status=state["status"],
            response=state["response"], plan=state["plan"], trace=state["trace"],
            results=state["results"],
        )
        if self.audit_db is not None:
            record_run(request_id, result.intent, result.status, result.trace, self.audit_db)
        return result
