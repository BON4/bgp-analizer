# ARCHITECTURE.md — архитектура POC

## Поток данных
```text
FRR Testbed -> BMP Adapter ----+
RIPE RIS -> MRT Reader --------+-> Normalized BGP Event Model
RouteViews -> MRT Reader ------+             |
                                           Event Correlator
                                                  |
                                           Feature Extraction
                                                  |
                         +------------------------+------------------+
                         |                        |                  |
                      Threshold              Rule-based      ML (RF / GBDT)
                         +------------------------+------------------+
                                                  |
                                  Calibration + Observability-Aware XAI
                                      (TreeSHAP + Incident Card)
                                                  |
                              class + calibrated_prob + SHAP evidence + card
                                                  |
                                         Metrics / Faithfulness / CSV
```

> Примечание: топологическая локализация эпицентра на базе **Spatio-Temporal GNN** отложена за пределы базового POC (Phase E+ / ADR-008); схема Ground Truth на Фазе B заранее сохраняет `topology_graph.json` и поля эпицентра.

## Компоненты
| Компонент | Ответственность | Технология-кандидат |
|---|---|---|
| FRR Testbed | BGP-топология и инъекция сценариев | FRRouting, Docker Compose |
| BMP Collector | Приём BMP от FRR | Go или проверенная реализация |
| MRT Reader | Исторические MRT | CAIDA BGPStream |
| Input Adapters | Общая модель | Go |
| Event Correlator | Группировка атомарных событий | Go |
| Feature Extractor | Признаки | Go или Python |
| Classifier | Baselines (Threshold, Rules, RF) и основная модель GBDT | Python, scikit-learn / LightGBM / XGBoost |
| Calibration & XAI | Post-hoc калибровка (Platt/Isotonic), Observability-Aware TreeSHAP, Incident Card | Python, shap, scikit-learn |
| Experiment Runner | Повторяемые серии (вкл. faithfulness/stability XAI) | Python |
| Storage | Сырые записи и результаты | JSONL/CSV/Parquet |
| Analysis | Метрики и графики | pandas/numpy/sklearn/matplotlib |

## Границы
Адаптер декодирует исходный формат и сохраняет происхождение и доступные поля. Нормализованная модель не должна стирать различия наблюдаемости BMP/MRT. Коррелятор формирует логические события, но не назначает причинную метку. Feature Extractor учитывает доступность полей. Classifier не получает Ground Truth. Experiment Runner фиксирует все параметры и артефакты.

## Контракты
Нормализованная запись — см. `SPEC.md`. Логическое событие должно позволять восстановить event ID, временные границы, метод/параметры корреляции, grouping key, число исходных записей, источники/пиров, ссылки на raw и качество данных. Конкретные поля уточнить при реализации и зафиксировать в `DECISIONS.md`.

Результат классификации и XAI (`IncidentCard`) должен содержать `event_id`, предсказанный класс (или `UNKNOWN`), калиброванную вероятность (`calibrated_probability`, либо явный флаг `is_calibrated: false`), top-k SHAP-факторов (`feature`, `value`, `shap_value`, `direction`, `human_readable_reason`), блок `observability_notes` (какие признаки недоступны для данного `source_type`, например `peer_state` в MRT), версию модели/конфигурации и разложенное время обработки (`inference_ms`, `explanation_ms`).

## Порядок обработки
1. Получить BMP/MRT.
2. Декодировать профильным адаптером.
3. Нормализовать, сохранить provenance и `observed_fields` / `missing_fields`.
4. Передать коррелятору.
5. Сформировать логическое событие.
6. Рассчитать признаки и availability mask (недоступные поля → `NaN`/`null`, без подмены).
7. Применить baseline / GBDT.
8. Применить post-hoc калибровку и проверку порога `UNKNOWN`.
9. Вычислить Observability-Aware TreeSHAP и сформировать `IncidentCard` (бюджет шагов 6–9: `≤ 5 s`).
10. Записать prediction, карточку объяснения, метрики (включая faithfulness/stability на этапе оценки), manifest и логи.

## Предлагаемая структура репозитория
```text
bgp-event-intelligence/
  README.md
  docs/
  cmd/{bmp-collector,event-correlator,replay}/
  internal/{bgp,bmp,mrt,normalize,correlate,features,classify,metrics}/
  testbed/{docker-compose.yml,frr/,scenarios/}
  data/{raw,processed,manifests}/
  ml/{notebooks,training,evaluation}/
  experiments/{configs,results}/
  scripts/{download,preprocess,analyze}/
  tests/{unit,integration,fixtures}/
```

На первом этапе для MRT использовать BGPStream, не писать собственный MRT parser. Решение о BMP collector и форматах хранения зафиксировать отдельно.
