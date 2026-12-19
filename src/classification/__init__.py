"""Classification, calibration, and XAI package (planned for Phase D).

Per AGENTS.md, ROADMAP.md, and DECISIONS.md (ADR-005..ADR-008):
- Stage 1 implements data exploration and minimal event correlation only.
- Phase D will implement Threshold, Structural Rule-based, Random Forest baselines,
  and the primary GBDT + Post-hoc Calibration + Observability-Aware TreeSHAP
  (Incident Card + Faithfulness/Stability evaluation) pipeline within a <= 5 s budget
  using group-aware train/validation/test splits on FRR/BMP Ground Truth data.
- Topological epicenter localization (ST-GNN) is deferred beyond the base POC (Phase E+).
"""
