# TraffiQ — Knowledge Representation

Implemented in [facts.py](file:///D:/TraffiQ%201/app/ai/facts.py), [knowledge_base.py](file:///D:/TraffiQ%201/app/ai/knowledge_base.py), and [bmrcl_metro_network.json](file:///D:/TraffiQ%201/Data/transit/bmrcl_metro_network.json).

## 1. Entity & Relationship Ontology (`TrafficKnowledgeBase`)
- **Entities**: `City`, `Area`, `Road`, `TrafficCondition`, `HistoricalTrafficPattern`, `CongestionHotspot`, `Holiday`, `TrafficIncident`, `RoadClosure`, `BusStop`, `BusRoute`, `MetroStation`, `MetroLine`, `Journey`, `Advisory`.
- **Semantic Triples**: `(Area, belongs_to, City)`, `(Road, located_in, Area)`, `(TrafficIncident, affects, Area)`, `(Holiday, applicable_to, Region)`, `(MetroStation, belongs_to, MetroLine)`, `(MetroStation, connects_to, MetroStation)`, `(MetroStation, interchange_with, MetroStation)`, `(BusRoute, serves, BusStop)`, `(TrafficPrediction, describes, Area)`, `(Advisory, based_on, TrafficPrediction)`.

## 2. Structured Fact Schemas
- `TrafficPredictionFact(city, area, datetime_str, condition, predicted_value, unit, model_name, model_version)`
- `ActiveIncidentFact(incident_id, affected_location, affected_road, category, severity, valid_from, valid_until, diversion_details)`
- `HolidayFact(date, name, region, is_holiday, is_long_weekend, long_weekend_length, is_weekend)`
- `MetroConnectionFact(source_station, destination_station, line, line_colour, distance_km)`

## 3. Architecture Flow Diagram
```mermaid
flowchart TD
  ML[Trained ML Models] --> KB[TrafficKnowledgeBase]
  CAL[Karnataka DPAR / Regional Holidays] --> KB
  INC[Verified Active Incidents] --> KB
  NET[BMRCL Metro Graph & BMTC Network] --> KB
  KB --> FC[ForwardChainingEngine: Rules R01-R13]
  KB --> BC[BackwardChainingEngine: Goal Proof]
  FC --> CR[Priority Conflict Resolution]
  CR --> ADV[Explainable Advisory & Trace]
```
