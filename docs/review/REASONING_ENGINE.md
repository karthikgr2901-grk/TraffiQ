# TraffiQ — Logical Reasoning & Inference Engine

Implemented in [rules.py](file:///D:/TraffiQ%201/app/ai/rules.py) and [inference_engine.py](file:///D:/TraffiQ%201/app/ai/inference_engine.py).

## 1. Forward Chaining with Conflict Resolution
- Rules are ordered by explicit integer priority (`1` = highest):
  - **Priority 1**: `R12` (Verified closure overrides favourable LOW prediction), `R04` (Verified road closure warning)
  - **Priority 2**: `R04B` (Construction & accident safety advisory)
  - **Priority 3**: `R10` (Public transport service disruption warning)
  - **Priority 4**: `R01` (HIGH traffic warning)
  - **Priority 5**: `R02` (Alternative road route), `R03` (Metro alternative), `R05` (Closure bypass), `R08` (Better departure window)
  - **Priority 6**: `R06` (Verified holiday), `R07` (Long weekend), `R13` (Grounded holiday evidence check)
  - **Priority 7**: `R09` (Relatively favourable LOW advisory), `R11` (Insufficient model data warning)
- **Loop Prevention**: `fired_rule_ids` tracks each rule fired per reasoning cycle and `kb.assert_fact(...)` deduplicates identical predicate-argument bindings, guaranteeing termination within at most `max_iterations` cycles.

## 2. Backward Chaining Goal Verification
`BackwardChainingEngine.prove(kb, "is_suitable_alternative_available")` checks whether supporting subgoals (`valid_metro_journey_exists`, `valid_bus_journey_exists`, `lower_traffic_departure_window`, `valid_alternative_route_exists`) are provable from asserted facts.

## 3. Example Verified Execution Trace
For Bengaluru (`Koramangala`, `2026-01-26`, `09:00`):
- **Initial Facts**: `traffic_prediction(condition="HIGH")`, `verified_holiday(name="Republic Day")`, `verified_long_weekend(length_days=3)`, `valid_metro_journey_exists`, `valid_bus_journey_exists`, `valid_alternative_route_exists`.
- **Rules Fired**: `R01`, `R02`, `R03`, `R06`, `R07`, `R13` (plus `R08` when a lower-congestion hour exists).
- **Primary Conclusion**: High traffic warning paired with alternative route, Namma Metro, and Republic Day long-weekend context.
