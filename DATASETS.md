# DATASETS.md — источники данных и разметка

## Контуры
**FRR/BMP:** лабораторные контролируемые сценарии с Ground Truth. Генератор сохраняет seed, topology, config, injection times, affected peers/prefixes и версии ПО. Ground Truth не передавать модели как признак.

**RIPE RIS/RouteViews:** анализ реальных распределений, burst-периодов, повторяемости префиксов, проверка коррелятора и внешняя оценка переносимости. Без независимых причинных меток не вычислять supervised causal Macro-F1.

## RIPE RIS
- Архив: https://data.ris.ripe.net/
- RIS Live: https://ris-live.ripe.net/
- Описание: https://www.ripe.net/analyse/internet-measurements/routing-information-service-ris/

`bview` — снимки таблиц; `update` — архивные изменения. Пилот: выбрать 1–3 RRC, взять 1–3 дня UPDATE, при необходимости скачать соседние RIB, проверить timestamps/types/объём/целостность, сохранить URL, дату и checksum.

## RouteViews
- https://www.routeviews.org/
- https://archive.routeviews.org/

Использовать как дополнительный источник переносимости. Коллекторы видят разные части маршрутизации, не полные копии глобальной таблицы.

## CAIDA BGPStream
- https://bgpstream.caida.org/
- https://github.com/CAIDA/bgpstream

Использовать для извлечения и фильтрации RIPE RIS/RouteViews. На первом этапе не писать собственный MRT parser; проверить установку/API для выбранной ОС и Python.

## Исторические инциденты
https://github.com/li-ch/bgp-incidents — перед использованием проверить состав, происхождение меток, исходные измерения и лицензию. Не заменяет Ground Truth для CLIENT_RECONNECT, PEER_FAILURE и POLICY_CHANGE.

## Ограничения
Публичные коллекторы показывают, что изменилось в наблюдаемой маршрутной информации, но не всегда почему. Burst не равен отказу. Отсутствие peer-down в MRT не доказывает отсутствие падения сессии. Недоступные поля — unknown, не false. BMP и MRT сравнивать с учётом наблюдаемости.

## Пилотный Data Exploration
1. Выбрать один RIPE RIS collector.
2. Скачать 1–3 дня UPDATE.
3. Сохранить raw, URL, дату, checksum.
4. Извлечь timestamp, peer, record type, prefix, AS_PATH, NEXT_HOP, доступные атрибуты.
5. Сохранить JSONL/Parquet.
6. Построить временные ряды announcements/withdrawals.
7. Посчитать уникальные префиксы и пиров.
8. Исследовать recurrence и inter-arrival.
9. Найти burst при нескольких порогах.
10. Изучить префиксы, AS_PATH, NEXT_HOP и динамику по пирам.
11. Не приписывать burst причин без подтверждения.
12. Использовать наблюдения для реалистичных FRR-сценариев.

## Ground Truth
Лабораторный журнал содержит `scenario_id`, `incident_id`, `class`, `seed`, `injection_start_utc`, `injection_end_utc`, `topology_version`, ссылку на `topology_graph.json`, `affected_peers`, `affected_prefixes`, а также опциональные поля локализации эпицентра (`root_cause_node_id`, `root_cause_edge_id` — задел под отложенное расширение E10 / ST-GNN). Это отдельный источник разметки, не feature input. Для лабораторных примеров использовать документальные IP диапазоны.

## Воспроизводимость
Для каждого набора фиксировать URL, дату загрузки, временной диапазон, collector, checksum, фильтры, версию BGPStream, число исходных/обработанных записей. Raw хранить отдельно и не перезаписывать.
