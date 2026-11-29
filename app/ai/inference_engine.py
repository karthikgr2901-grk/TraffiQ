"""Forward-Chaining & Backward-Chaining AI Inference Engine with step-by-step trace."""
from __future__ import annotations

from typing import Any

from app.ai.knowledge_base import TrafficKnowledgeBase
from app.ai.rules import RULES, Rule


class ForwardChainingEngine:
    """Data-driven forward-chaining engine with loop prevention and priority conflict resolution."""

    def __init__(self, rules: list[Rule] | None = None, max_iterations: int = 12) -> None:
        self.rules = sorted(rules or RULES, key=lambda r: (r.priority, r.rule_id))
        self.max_iterations = max_iterations

    def run(self, kb: TrafficKnowledgeBase) -> dict[str, Any]:
        initial_facts = [f.to_dict() for f in kb.facts]
        fired_rule_ids: set[str] = set()
        trace: list[dict[str, Any]] = []
        derived_conclusions: list[dict[str, Any]] = []

        for iteration in range(1, self.max_iterations + 1):
            progress = False
            for rule in self.rules:
                if rule.rule_id in fired_rule_ids:
                    continue
                if rule.condition(kb):
                    pred, args = rule.action(kb)
                    added = kb.assert_fact(pred, args, source=f"Rule:{rule.rule_id}")
                    fired_rule_ids.add(rule.rule_id)
                    step = {
                        "iteration": iteration,
                        "rule_id": rule.rule_id,
                        "rule_name": rule.name,
                        "priority": rule.priority,
                        "rule_definition": rule.description,
                        "derived_fact": pred,
                        "derived_details": args,
                    }
                    trace.append(step)
                    derived_conclusions.append({
                        "rule_id": rule.rule_id,
                        "priority": rule.priority,
                        "conclusion": pred,
                        "message": args.get("message", ""),
                    })
                    if added:
                        progress = True
            if not progress:
                break

        # Conflict resolution: select highest-priority conclusion (lowest priority number)
        derived_conclusions.sort(key=lambda c: (c["priority"], c["rule_id"]))
        primary_conclusion = derived_conclusions[0] if derived_conclusions else {
            "rule_id": "DEFAULT",
            "priority": 7,
            "conclusion": "moderate_traffic_guidance",
            "message": "Moderate (NEUTRAL) traffic conditions expected; allow standard travel buffer.",
        }

        return {
            "method": "Forward Chaining (Conflict Resolution by Rule Priority)",
            "initial_facts": initial_facts,
            "rules_evaluated_count": len(self.rules),
            "rules_fired": [t["rule_id"] for t in trace],
            "inference_trace": trace,
            "derived_conclusions": derived_conclusions,
            "primary_conclusion": primary_conclusion,
            "knowledge_graph": kb.to_dict(),
        }


class BackwardChainingEngine:
    """Goal-driven backward chaining to test whether a travel alternative goal is provable."""

    GOAL_SUBGOALS: dict[str, list[str]] = {
        "is_suitable_alternative_available": [
            "valid_metro_journey_exists",
            "valid_bus_journey_exists",
            "lower_traffic_departure_window",
            "valid_alternative_route_exists",
        ],
        "is_route_safe_from_closures": [
            "no_active_road_closure",
        ],
    }

    def prove(self, kb: TrafficKnowledgeBase, goal: str = "is_suitable_alternative_available") -> dict[str, Any]:
        subgoals = self.GOAL_SUBGOALS.get(goal, [])
        checked = []
        proven = False

        if goal == "is_suitable_alternative_available":
            for sg in subgoals:
                satisfied = kb.has_fact(sg)
                checked.append({"subgoal": sg, "satisfied": satisfied, "evidence": [f.to_dict() for f in kb.get_facts(sg)]})
                if satisfied:
                    proven = True
        elif goal == "is_route_safe_from_closures":
            has_closure = kb.has_fact("verified_road_closure")
            satisfied = not has_closure
            checked.append({"subgoal": "no_active_road_closure", "satisfied": satisfied, "evidence": [f.to_dict() for f in kb.get_facts("verified_road_closure")]})
            proven = satisfied

        return {
            "method": "Backward Chaining (Goal Verification)",
            "goal": goal,
            "proven": proven,
            "subgoals_checked": checked,
        }
