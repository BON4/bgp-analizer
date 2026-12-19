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
                      Threshold              Rule-based           ML
                         +------------------------+------------------+
                                                  |
                                         class + confidence + evidence
                                                  |
                                             Metrics / CSV
```

## Компоненты
| Компонент | Ответственность | Технология-кандидат |
|---|---|---|
| FRR Testbed | BGP-топология и инъекция сценариев | FRRouting, Docker Compose |
| BMP Collector | Приём BMP от FRR | Go или проверенная реализация |
| MRT Reader | Исторические MRT | CAIDA BGPStream |
| Input Adapters | Общая модель | Go |
| Event Correlator | Группировка атомарных событий | Go |
| Feature Extractor | Признаки | Go или Python |
| Classifier | Baseline и ML | Python, scikit-learn |
| Experiment Runner | Повторяемые серии | Python |
| Storage | Сырые записи и результаты | JSONL/CSV/Parquet |
| Analysis | Метрики и графики | pandas/numpy/sklearn/matplotlib |

## Границы
Адаптер декодирует исходный формат и сохраняет происхождение и доступные поля. Нормализованная модель не должна стирать различия наблюдаемости BMP/MRT. Коррелятор формирует логические события, но не назначает причинную метку. Feature Extractor учитывает доступность полей. Classifier не получает Ground Truth. Experiment Runner фиксирует все параметры и артефакты.

## Контракты
Нормализованная запись — см. `SPEC.md`. Логическое событие должно позволять восстановить event ID, временные границы, метод/параметры корреляции, grouping key, число исходных записей, источники/пиров, ссылки на raw и качество данных. Конкретные поля уточнить при реализации и зафиксировать в `DECISIONS.md`.

Результат классификации должен содержать event ID, класс, confidence, evidence/признаки, версию модели/конфигурации и время результата.

## Порядок обработки
1. Получить BMP/MRT.
2. Декодировать профильным адаптером.
3. Нормализовать, сохранить provenance.
4. Передать коррелятору.
5. Сформировать логическое событие.
6. Рассчитать признаки и availability mask.
7. Применить baseline/ML.
8. При необходимости вернуть UNKNOWN.
9. Записать prediction и метрики.
10. Сохранить manifest и логи.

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
