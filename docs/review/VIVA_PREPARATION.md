# TraffiQ — Viva Preparation Q&A

1. **What is the objective of TraffiQ?**  
   TraffiQ unifies historical traffic ML prediction, regional holiday calendars, multimodal route planning (OSRM + BMRCL Namma Metro + BMTC), verified traffic news, and symbolic AI reasoning in one map-first platform.
2. **Which AI algorithms are implemented?**  
   Supervised regression/classification (`RoadMeanBaseline`, `Ridge`, `RandomForest`, `GradientBoosting`, `HistGradientBoosting`), unsupervised `KMeans` hotspot clustering (`k=2`, Silhouette `0.4711`), local graph search (`BFS`, `Dijkstra`, `A*`), and symbolic `ForwardChainingEngine` + `BackwardChainingEngine`.
3. **Why was `RoadMeanBaseline` selected for Bengaluru daily congestion over `RandomForest`?**  
   On the chronological validation split (`2023-10-30`–`2024-03-18`), `RoadMeanBaseline` achieved lower MAE (`15.7562` vs `15.8366`) and test MAE (`16.0641`, R² `0.2533`) because within-road day-to-day noise in the Kaggle CSV is high; selecting it avoids overfitting.
4. **What is the prediction target?**  
   Bengaluru daily model predicts daily `Congestion Level` (`0–100%`) and `Traffic Volume`; Bengaluru hourly model predicts BTP junction `jam_share_pct`; Chennai/Delhi/Hyderabad/Mumbai/Pune models predict hourly corridor `speed_kmph`.
5. **How was the dataset preprocessed?**  
   Via `ml/preprocessing.py`: string standardization, date parsing, duplicate checking, physical bound validation (preserving genuine peaks), invalid GeoJSON segment filtering (7 in Delhi, 5 in Pune), and verified coordinate mapping.
6. **What is data leakage, and how did you prevent it?**  
   Using simultaneous or future targets at inference time causes leakage. We excluded `Average Speed`, `Travel Time Index`, `Road Capacity Utilization`, and `Environmental Impact` (`r > 0.999` with volume) from `feature_schema`, and fit imputers/encoders strictly on training splits.
7. **Why use chronological splitting instead of random splitting?**  
   Random splitting leaks future traffic observations into past training folds; chronological splitting (`70/15/15`) tests generalization forward in time (`2024-03-18` to `2024-08-09`).
8. **How are holiday effects handled?**  
   Verified Karnataka DPAR 2026 notifications and `python-holidays` calendars supply `is_holiday`, `is_pre_holiday`, `is_post_holiday`, and `is_long_weekend` flags. Where historical data is insufficient to prove a festival multiplier, Rule `R13` presents holiday context qualitatively without inventing fake percentages.
9. **How is knowledge represented?**  
   In `app/ai/facts.py` and `app/ai/knowledge_base.py` using structured fact dataclasses (`TrafficPredictionFact`, `ActiveIncidentFact`, `HolidayFact`, `MetroConnectionFact`), entity types, and semantic relation triples `(Subject, Predicate, Object)`.
10. **What is a knowledge base?**  
    A structured store of domain entities, relationships, and grounded working-memory facts separate from imperative control flow, consumed by our inference engine.
11. **How does forward chaining work?**  
    `ForwardChainingEngine` starts from initial facts in `TrafficKnowledgeBase`, iteratively evaluates production rules `R01`–`R13`, fires satisfied rules (tracking `fired_rule_ids` to prevent loops), asserts derived facts, and resolves conflicts by rule priority (`1` highest).
12. **Which inference rules are implemented?**  
    14 rules (`R01`–`R13` + `R04B`) covering road closure overrides (`R12`, `R04`), safety advisories (`R04B`), transit disruptions (`R10`), high-traffic warnings (`R01`), route/metro/departure recommendations (`R02`, `R03`, `R05`, `R08`), calendar rules (`R06`, `R07`, `R13`), low-traffic guidance (`R09`), and unsupported-data guards (`R11`).
13. **How does Dijkstra's Algorithm work?**  
    Maintains a min-priority queue of stations ordered by cumulative track distance (`km`), guaranteeing optimal minimum-cost paths over non-negative edge weights (`app/ai/search_algorithms.py`).
14. **How does A\* Search work?**  
    Orders the frontier by `f(n) = g(n) + h(n)`, where `g(n)` is cumulative track distance and `h(n)` is the admissible Haversine straight-line distance to the destination station, matching Dijkstra's optimal cost with fewer expanded nodes.
15. **How are metro stations represented?**  
    As nodes (`lat`, `lon`, `lines`) and bidirectional weighted edges (`cost` in km, `line`, `line_colour`) in `TransportGraph` built from `Data/transit/bmrcl_metro_network.json` (88 operational stations across Purple, Green, Yellow, Pink Phase 1).
16. **How are AI components integrated?**  
    A prediction query triggers ML inference -> `TrafficKnowledgeBase` grounding (with calendar, active non-expired incidents, and transit availability) -> `ForwardChainingEngine` + `BackwardChainingEngine` -> explainable JSON trace rendered in `/` and `/advisor`.
17. **How is model accuracy evaluated?**  
    Using held-out test MAE, RMSE, MSE, R², WAPE for regression, and Accuracy, Balanced Accuracy, Macro F1, HIGH Precision/Recall, and Confusion Matrices for classification — never training accuracy.
18. **What are the current limitations?**  
    Bengaluru CSV ends in August 2024 and is daily-only; GeoJSON speed files lack calendar dates; live metro/bus departure timetables and motorcycle routing profiles are unavailable without live GTFS/Valhalla feeds.
19. **How is TraffiQ different from a conventional navigation website?**  
    It combines multi-city predictive ML models, symbolic forward/backward-chaining reasoning, transparent uncertainty/limitations, holiday-aware calendar intelligence, and local graph search algorithms rather than acting as a black-box turn-by-turn clone.
20. **What are the expected future improvements?**  
    Integrating live BMRCL/BMTC GTFS-Realtime feeds, streaming traffic telemetry for continuous model retraining, and a dedicated Valhalla motorcycle costing profile.
