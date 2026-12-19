# SPEC.md — техническое задание POC

## Назначение и цель
POC для исследования «Метод корреляции и классификации массовых BGP-событий для выявления причин изменений маршрутов». Проверяется, улучшают ли временная корреляция и структурные характеристики различение массовых событий относительно простых пороговых правил при приемлемой задержке и вычислительной стоимости. Это спецификация, не отчёт о результатах.

## Исследовательские вопросы
- RQ1: насколько временная корреляция улучшает выделение логических событий из атомарных BGP-сообщений?
- RQ2: помогают ли структурные характеристики различать события с похожей интенсивностью UPDATE?
- RQ3: переносится ли метод с FRR-сценариев на исторические BGP-потоки?
- RQ4: как качество и задержка меняются при ширине окна, idle-time, числе пиров и интенсивности?
- RQ5: насколько достоверны (faithful) и устойчивы (stable) SHAP-объяснения классификации BGP-инцидентов с учётом различий наблюдаемости BMP и MRT в рамках операционного бюджета ≤ 5 с?

## Таксономия
`CLIENT_RECONNECT`, `PEER_FAILURE`, `ROUTE_INSTABILITY`, `POLICY_CHANGE`, `TOPOLOGY_CHANGE`, `NORMAL_CONVERGENCE`, `UNKNOWN`. `NORMAL_BACKGROUND` следует отличать от `NORMAL_CONVERGENCE`. Recovery — отдельный класс или фаза `PEER_FAILURE` — открытый вопрос. Причинные метки публичным данным без независимого подтверждения не назначать.

## Контуры данных
- FRR/BMP: контролируемые лабораторные сценарии с Ground Truth.
- RIPE RIS и RouteViews/MRT: реалистичность, распределения, burst-периоды и внешняя проверка.

BMP и MRT неэквивалентны по наблюдаемости. Сохранять `source_type` и доступные поля; недоступные признаки помечать unknown. Отсутствие peer-down в MRT не означает отсутствие падения сессии. MRT не преобразовывать искусственно в BMP.

## Функциональные требования
1. BMP и MRT adapters к общей модели.
2. UTC timestamps, происхождение записи, source/collector/peer, тип записи и доступные атрибуты.
3. Event Correlator: fixed/sliding/idle-time/hybrid, out-of-order, watermark, несколько одновременных событий, детерминированность, логирование причин открытия/закрытия.
4. Feature extraction по перечню ниже с явной маской доступности признаков (без подмены недоступных полей на `0`/`false`).
5. Сравнение baselines (`Threshold`, `Structural Rule-based`, `Random Forest`) и основной модели **`Gradient Boosting (GBDT) + Observability-Aware TreeSHAP`** на одинаковых group-aware split.
6. Post-hoc калибровка вероятностей (Platt/Isotonic) и порог `UNKNOWN`, настраиваемые только на validation.
7. Генерация структурированной **карточки инцидента (Incident Card)**: класс, калиброванная вероятность (или явная пометка `uncalibrated`), top-k SHAP-факторов с направлением и величиной вклада, а также явные примечания по наблюдаемости признаков (BMP vs MRT).
8. Experiment Runner с seed, конфигурацией, версиями и manifest.
9. Экспорт классов, калиброванных вероятностей, SHAP-объяснений/карточек, метрик (включая faithfulness, stability, ECE/Brier) и результатов в рамках целевого бюджета инференса и объяснения **≤ 5 с**.

## Нормализованная запись
Стартовая Go-модель:
```go
type NormalizedBGPRecord struct {
    Timestamp      time.Time      `json:"timestamp"`
    SourceType     string         `json:"source_type"` // bmp, mrt
    SourceID       string         `json:"source_id"`
    CollectorID    string         `json:"collector_id,omitempty"`
    PeerASN        uint32         `json:"peer_asn,omitempty"`
    PeerAddress    string         `json:"peer_address,omitempty"`
    PeerState      *string        `json:"peer_state,omitempty"`
    RecordType     string         `json:"record_type"`
    Prefix         string         `json:"prefix,omitempty"`
    ASPath         []uint32       `json:"as_path,omitempty"`
    NextHop        string         `json:"next_hop,omitempty"`
    Attributes     map[string]any `json:"attributes,omitempty"`
    ObservedFields []string       `json:"observed_fields,omitempty"`
}
```
Неизвестные значения не кодировать как `false`/`0`. JSONL удобен для отладки, Parquet — для аналитики; raw MRT хранить отдельно.

## Признаки
`update_count`, `announcement_count`, `withdrawal_count`, `withdrawal_announcement_ratio`, `unique_prefix_count`, `unique_peer_count`, `updates_per_prefix`, `prefix_recurrence`, `inter_arrival_mean/std`, `burst_count`, `burst_duration`, `prefix_overlap`, `as_path_change_count`, `next_hop_change_count`, `peer_state_change_count`.

Jaccard: `J(A,B)=|A∩B|/|A∪B|`; пустые множества обработать явно. Проверить относительные признаки и маски доступности.

## Корреляция
Методы: fixed window, sliding window, idle-time window, hybrid. Кандидаты `Δt = 1, 5, 10, 30 секунд`; `τ_idle` определить после пилота. Зафиксировать ключ группировки (global/peer/collector/combined), границы события, объединение соседних окон и разделение параллельных всплесков.

## FRR Testbed и Ground Truth
Начать с 2–4 FRR-узлов; затем расширять топологию. Сценарии: CLIENT_RECONNECT, PEER_FAILURE, ROUTE_INSTABILITY, POLICY_CHANGE, TOPOLOGY_CHANGE, NORMAL_CONVERGENCE, NORMAL_BACKGROUND. Сохранять seed, топологию (`topology_graph.json`), конфигурацию, время инъекции, затронутые пиры/префиксы, опциональные поля эпицентра (`root_cause_node_id`, `root_cause_edge_id` — задел под отложенную топологическую локализацию) и версии ПО. Ground Truth — отдельный журнал, не входной признак модели.

## Разделение данных
Не делить случайно соседние окна одного инцидента. Train/validation/test разделять по инцидентам, сценариям, seed и/или топологиям. Для публичных данных использовать временное разделение.

## Метрики
Классификация: per-class precision/recall, Macro-F1 (основная), Weighted-F1, confusion matrix, FPR с определённой единицей анализа.
Калибровка: Expected Calibration Error (ECE), Brier score (оценивается на отложенном test после калибровки на validation).
Объяснимость (XAI): faithfulness (deletion/insertion AUC, comprehensiveness, sufficiency), stability (устойчивость top-k SHAP-факторов между seeds/folds), а также корректность observability-aware фильтрации (отсутствие ложных утверждений про `peer_state` на MRT-событиях).
Корреляция: качество сегментации, пропущенные инциденты, ложные объединения, фрагментация одного инцидента, detection latency.
Задержка (целевой бюджет инференса + объяснения **≤ 5 с**; прежний жёсткий лимит `< 50 ms` снят — см. ADR-005): `aggregation_wait`, `feature_and_inference_latency`, `explanation_latency` (SHAP + Incident Card), `end_to_end_detection_latency`; показывать p50/p95/p99. Не выдавать короткую processing/inference latency за полную задержку при секундном окне.
Производительность: messages/s, route updates/s, при необходимости unique prefixes/s, потерянные BMP-сообщения, CPU, RAM, backlog, очереди.
Статистика: повторы с разными seed, среднее/SD/CI, парные сравнения на одинаковых тестовых сценариях. Пять повторов — ранний smoke-test, не автоматическое основание для статистических выводов.

## Тесты
Unit: типы записей, UTC, отсутствующие атрибуты, ratio без деления на ноль, Jaccard, закрытие окон, out-of-order, детерминированность.
Integration: FRR→BMP, MRT→normalized, normalized→correlator→features→classifier, полный сценарий с Ground Truth.
Data quality: дубликаты, timestamp, неизвестные типы, неполные AS_PATH, некорректные префиксы, баланс входных/обработанных записей.

## Воспроизводимость
Каждый run сохраняет manifest, git commit, версии ОС/Docker/FRR/Go/Python/библиотек, topology config, seed, источник/временной диапазон/checksum, параметры, split IDs, raw, normalized, features, Ground Truth, predictions, metrics и logs. Raw не перезаписывать; большие архивы не хранить в Git.

## Технические источники
RFC 4271: https://www.rfc-editor.org/rfc/rfc4271
RFC 7854: https://www.rfc-editor.org/rfc/rfc7854
RFC 6396: https://www.rfc-editor.org/rfc/rfc6396
RIPE RIS: https://data.ris.ripe.net/
RouteViews: https://www.routeviews.org/
CAIDA BGPStream: https://bgpstream.caida.org/
FRRouting: https://frrouting.org/
scikit-learn: https://scikit-learn.org/stable/
