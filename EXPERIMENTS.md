# EXPERIMENTS.md — экспериментальная методика

## Матрица
| ID | Данные | Цель |
|---|---|---|
| E1 | FRR/BMP | Корректность сбора и нормализации |
| E2 | FRR/BMP | Сравнение корреляции |
| E3 | FRR/BMP | Threshold/rule-based/ML |
| E4 | RIPE RIS/MRT | Распределения и burst-периоды |
| E5 | RouteViews/MRT | Переносимость |
| E6 | Подтверждённые инциденты | Дополнительная проверка известных случаев |
| E7 | FRR с изменёнными параметрами | Устойчивость к топологии и интенсивности |
| E8 | Неизвестные/составные FRR | Проверка UNKNOWN и калибровки |
| E9 | FRR/BMP + RIPE RIS/MRT | XAI: Faithfulness, Stability, Calibration и Observability-Aware Incident Cards (TreeSHAP поверх GBDT) |
| E10 *(отложен, Phase E+)* | FRR/BMP mesh (8–12 узлов) | Топологическая локализация эпицентра (ST-GNN vs эвристический baseline) |

## Переменные
Тип сценария, интенсивность, Δt, алгоритм, число узлов/пиров/префиксов, доля повторно изменяемых префиксов, burst duration, background activity, τ_idle, источник и доступность peer-state. Единицу интенсивности определить явно: BMP messages/s, route updates/s и unique prefixes/s — разные величины.

## Корреляция
Сравнить fixed, sliding, idle-time и hybrid. Кандидаты Δt: 1, 5, 10, 30 секунд; τ_idle выбрать после пилота. Исследовать grouping key: global, peer, collector, combined. Определить начало/конец события, объединение соседних окон и разделение параллельных всплесков.

## Модели
1. Threshold-based: интенсивность UPDATE и простые пороги (baseline).
2. Structural rule-based: withdrawals/announcements, число префиксов, recurrence, peer-state (baseline).
3. Random Forest (ML baseline).
4. **Gradient Boosting (GBDT) + Post-hoc Calibration + Observability-Aware TreeSHAP** (основная модель POC): конкретную реализацию с нативной поддержкой `NaN` (`HistGradientBoostingClassifier` / `LightGBM` / `XGBoost`) выбрать и зафиксировать в `DECISIONS.md` перед Фазой D.

Одинаковые group-aware split и сопоставимые признаки обязательны.

## Калибровка, XAI и UNKNOWN
- **Калибровка:** post-hoc калибровка вероятностей (Platt scaling / Isotonic regression) обучается исключительно на validation split и оценивается на test по **ECE** и **Brier score**. Некалиброванный score запрещено называть вероятностью.
- **UNKNOWN:** порог максимальной калиброванной вероятности `θ` настраивать только на validation. Можно дополнительно исследовать отрыв top-1/top-2 и необычность признаков. Отдельно измерять долю UNKNOWN, качество среди принятых классификаций и долю неизвестных событий, ошибочно классифицированных с высокой уверенностью.
- **Observability-Aware XAI (TreeSHAP):** для каждого инцидента вычисляются SHAP-вклады и формируется структурированная карточка (`IncidentCard`). Для MRT-событий недоступные признаки (`peer_state`) не интерпретируются как подтверждение стабильности сессии.
- **Оценка объяснений (E9):**
  - *Faithfulness:* deletion AUC, insertion AUC, comprehensiveness, sufficiency (маскирование top-k факторов по SHAP vs случайное маскирование).
  - *Stability:* устойчивость top-k SHAP-факторов (Jaccard / Spearman rank correlation) между разными seed и fold на одинаковых тестовых инцидентах.
  - *Observability soundness:* проверка доли ложных объяснений, ссылающихся на недоступные поля в MRT (цель — `0%`).

## Splits
Не делить соседние окна одного инцидента случайно. Train — выбранные сценарии/seed/параметры; validation — отдельные seed/параметры для настройки; test — отложенные инциденты, комбинации параметров и/или топологии. Для публичных данных использовать временное разделение. Дополнительно — изменённая топология, другая интенсивность, leave-one-scenario-family-out при достаточном объёме.

## Метрики
**Классификация и калибровка:** per-class precision/recall, Macro-F1 (основная), Weighted-F1, confusion matrix, FPR с определённой единицей анализа, **ECE**, **Brier score**.

**Объяснимость (XAI, E9):** deletion/insertion AUC, comprehensiveness, sufficiency, стабильность top-k факторов (Jaccard / rank correlation across seeds), observability soundness (0% ссылок на недоступные поля как на наблюдаемые факты).

**Корреляция:** качество сегментации, missed incidents, false merges, fragmentation одного инцидента, detection latency.

**Задержка (целевой бюджет инференса + XAI ≤ 5 с; ADR-005):** `aggregation_wait` (от первого сообщения до закрытия окна), `feature_and_inference_latency` (расчёт признаков + классификация + калибровка), `explanation_latency` (TreeSHAP + генерация Incident Card), `end_to_end_detection_latency` (от Ground Truth начала до готовой карточки). Показывать p50/p95/p99. Не выдавать короткую inference latency за полную задержку при секундном окне.

**Производительность:** messages/s, route updates/s, при необходимости unique prefixes/s, потерянные BMP messages, CPU, RAM, backlog, queue sizes.

**Статистика:** повторы с разными seed, mean/SD/CI, latency median/percentiles, paired comparisons на одинаковых test сценариях. Пять повторов — smoke-test; итоговое число выбрать по пилотной вариативности. Не заявлять значимость без корректного теста и независимой единицы наблюдения.

## Порядок
E1: сбор и нормализация. E2: сравнение окон и сегментации. E3: baselines и GBDT на group-aware split. E4/E5: публичные распределения и переносимость без неподтверждённых причинных меток. E7/E8: устойчивость, калибровка и UNKNOWN. E9: XAI faithfulness, stability и observability-aware Incident Cards. *(E10: ST-GNN локализация эпицентра — отложено до завершения базового POC.)*

Каждый вывод сопровождать описанием источника, единицы анализа, split, параметров окна, версии модели и ограничений наблюдаемости.
