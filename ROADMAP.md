# ROADMAP.md — этапы реализации

## Фаза A — Data Exploration
1. Установить BGPStream.
2. Скачать небольшой срез RIPE RIS.
3. Прочитать UPDATE.
4. Сохранить нормализованный CSV/Parquet.
5. Построить временные ряды и распределения.
6. Выбрать burst-периоды для ручного анализа.

**Готово, когда:** воспроизводимый скрипт извлечения и отчёт с первичной статистикой.

## Фаза B — минимальный FRR/BMP pipeline
1. Запустить 2–4 FRR-узла в Docker Compose.
2. Настроить BGP и сохранить `topology_graph.json`.
3. Подключить BMP collector и реализовать BMP Adapter (`source_type="bmp"`).
4. Сохранить сырые и нормализованные BMP-записи.
5. Сверить с состоянием FRR и независимым журналом Ground Truth (включая опциональные поля `root_cause_node_id`, `root_cause_edge_id` как задел на будущее).

**Готово, когда:** один сценарий проходит pipeline с достоверным Ground Truth.

## Фаза C — Correlator
1. Fixed window.
2. Idle-time window.
3. Feature extraction.
4. Unit/integration tests.
5. Replay-измерения.

**Готово, когда:** одинаковые вход и конфигурация дают одинаковые окна и признаки.

## Фаза D — Baselines, GBDT, Calibration и Observability-Aware XAI
1. Threshold baseline.
2. Structural rule-based baseline.
3. Group-aware split.
4. Random Forest baseline.
5. Gradient Boosting (GBDT) с нативной поддержкой пропусков (`NaN`).
6. Post-hoc калибровка вероятностей (Platt/Isotonic, ECE/Brier) и порог `UNKNOWN` только на validation.
7. Observability-Aware `TreeSHAP` + генератор структурированных карточек инцидента (`IncidentCard`) в бюджете `≤ 5 s`.
8. Оценка **Faithfulness** и **Stability** объяснений (E9).

**Готово, когда:** воспроизводимое сравнение baselines и `GBDT + TreeSHAP` на отложенных лабораторных инцидентах с измеренными Macro-F1, ECE/Brier, faithfulness/stability и разложенной задержкой.

## Фаза E — полный эксперимент (и отложенное расширение)
1. Расширить сценарии и топологии.
2. Провести повторения с разными seed.
3. Исследовать RIPE RIS и RouteViews (включая проверку observability-aware карточек на MRT без неподтверждённых причинных меток).
4. Проверить известные исторические инциденты, если позволяют данные.
5. Рассчитать метрики, доверительные интервалы, faithfulness/stability и латентность.
6. Подготовить графики и таблицы.
7. *(Отложенное расширение Phase E+ / E10 — после базового POC)*: расширение FRR до 8–12 узлов (mesh) и сравнение эвристической локализации эпицентра с **Spatio-Temporal GNN**.

## Сквозные критерии
Воспроизводимые конфигурации; raw не перезаписывается; фиксируются seed/версии/checksum; тесты покрывают missing fields и deterministic behavior; split без утечки; публичным событиям не приписываются неподтверждённые причины; latency разложена на `aggregation_wait`, `feature_and_inference_latency`, `explanation_latency` и `end_to_end_detection_latency` (бюджет инференса + XAI `≤ 5 s`); объяснения не ссылаются на недоступные поля MRT как на наблюдаемые факты.
