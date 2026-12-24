# BGP Event Intelligence Layer — Research POC

Исследовательский прототип (POC) системы корреляции и классификации массовых BGP-событий для выявления причин изменений маршрутной информации.

> **Статус реализации:** завершён **полный цикл POC (Фазы A–E: эксперименты E1–E5, E7, E8, E9)** — сводный научный отчёт доступен в [`PHASE_E_REPORT.md`](PHASE_E_REPORT.md).
> Топологическая локализация эпицентра (`ST-GNN`, Phase E+ / E10) отложена как следующее расширение (ADR-008); поля эпицентра и `topology_graph.json` уже интегрированы в Ground Truth.

---

## Документация проекта

- `AGENTS.md` — обязательные методологические и инженерные правила.
- `PROJECT_AUDIT.md` — аудит репозитория, окружения и ограничений.
- `PHASE_E_REPORT.md` — итоговый экспериментальный отчёт POC (E1–E9, 95% CI, E7 перенос 4→6 узлов, RIPE RIS vs RouteViews, TreeSHAP Faithfulness/Stability).
- `SPEC.md` — техническое задание POC.
- `ARCHITECTURE.md` — архитектура, границы компонентов и контракты.
- `DATASETS.md` — источники данных (FRR/BMP, RIPE RIS, RouteViews), ограничения и Ground Truth.
- `EXPERIMENTS.md` — методика, матрица экспериментов и метрики.
- `ROADMAP.md` — этапы реализации и критерии готовности.
- `DECISIONS.md` — журнал архитектурных решений (ADR).

---

## Структура репозитория (Этап 1)

```text
src/
  bgp/              # NormalizedBGPRecord, CorrelatedEvent, UTC/AS_PATH/prefix утилиты, JSONL/Parquet I/O
  ingestion/        # Загрузчик RIPE RIS (с SHA-256 provenance) и MRT Reader на базе CAIDA BGPStream
  normalization/    # MRT -> NormalizedBGPRecord адаптер (без подмены отсутствующих полей на 0/false)
  correlation/      # Минимальный EventCorrelator (fixed и sliding windows, группировка по peer/global/collector/combined)
  features/         # Базовые безопасные примитивы (safe_ratio, jaccard_similarity)
  classification/   # Заглушка для этапа D (ML и baseline-классификаторы)
  metrics/          # Инструменты первичного анализа (timeseries, IAT, bursts, recurrence, AS_PATH changes, графики)

scripts/
  download/         # download_ripe_ris.py
  preprocess/       # parse_mrt.py
  analyze/          # explore_bgp.py, run_correlator.py

tests/
  unit/             # Модульные тесты моделей, I/O, загрузчика, адаптера, анализатора и коррелятора
  integration/      # Интеграционный тест полного конвейера MRT -> анализ -> коррелятор

configs/
  experiment.example.yaml     # Шаблон конфигурации эксперимента

experiments/
  configs/pilot_rrc00.yaml    # Пилотная 10-минутная конфигурация для RIPE RIS rrc00
  results/                    # Выходные отчёты, CSV/JSON и графики (игнорируются Git)

data/
  raw/              # Сырые MRT-архивы (не перезаписываются, игнорируются Git)
  processed/        # Нормализованные JSONL/Parquet + metadata.json (игнорируются Git)
  manifests/        # Provenance-манифесты загрузок (игнорируются Git)

docker/
  bgpstream.Dockerfile        # Изолированный образ CAIDA BGPStream (libwandio + libbgpstream + pybgpstream)
```

---

## Установка и подготовка окружения

### 1. Локальное виртуальное окружение Python (`.venv`)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Изолированный контейнер CAIDA BGPStream (рекомендуется)

Так как `pybgpstream` требует системной C-библиотеки `libbgpstream` (и `libwandio >= 4.2.0`), для сохранения чистоты хостовой ОС рекомендуется собрать локальный Docker-образ:

```bash
docker build -f docker/bgpstream.Dockerfile -t bgp-event-intelligence-bgpstream:latest .
```

Если `libbgpstream` и `pybgpstream` уже установлены в вашем Python-окружении, `scripts/preprocess/parse_mrt.py` можно запускать напрямую без Docker.

---

## Инструкция запуска конвейера (Этап 1: Data Exploration + Correlator)

### Шаг 1. Загрузка исторических BGP UPDATE из RIPE RIS

Пример с использованием пилотной конфигурации (10 минут `rrc00`, 2 файла по 5 минут):

```bash
.venv/bin/python scripts/download/download_ripe_ris.py \
  --config experiments/configs/pilot_rrc00.yaml
```

Или с явным указанием параметров:

```bash
.venv/bin/python scripts/download/download_ripe_ris.py \
  --collector rrc00 \
  --start-utc 2024-01-15T00:00:00Z \
  --end-utc 2024-01-15T00:10:00Z \
  --raw-dir data/raw/ripe_ris \
  --manifests-dir data/manifests
```

Скрипт не перезаписывает уже загруженные сырые файлы, защищает от случайного скачивания больших архивов (`--allow-large-download` требуется при >48 файлах) и сохраняет JSON-манифест с URL, временем загрузки и SHA-256 checksum.

### Шаг 2. Чтение MRT через CAIDA BGPStream и нормализация (JSONL / Parquet)

Через Docker-образ CAIDA BGPStream:

```bash
docker run --rm -u "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  bgp-event-intelligence-bgpstream:latest \
  python scripts/preprocess/parse_mrt.py \
    --manifest data/manifests/ripe_ris_rrc00_20240115T000000Z_20240115T001000Z.json \
    --output-dir data/processed/ripe_ris \
    --format both
```

Поддерживаемые форматы вывода: `--format jsonl`, `--format parquet`, `--format both`.  
Также можно передавать явные файлы через `--input-files ...` или читать напрямую через `--use-broker`.

### Шаг 3. Первичный анализ данных и графики

```bash
.venv/bin/python scripts/analyze/explore_bgp.py \
  --input data/processed/ripe_ris/ris_rrc00_20240115T000000Z_20240115T001000Z.parquet \
  --config experiments/configs/pilot_rrc00.yaml
```

Скрипт формирует:
- `summary.json` — сводная статистика, распределение inter-arrival time, повторяемость префиксов, изменения `AS_PATH`, аудит доступности полей;
- `timeseries.csv`, `bursts.csv`, `top_prefixes.csv`, `top_peers.csv`, `as_path_changes.csv`;
- `plots/updates_timeseries.png`, `plots/inter_arrival_distribution.png`, `plots/prefix_recurrence_and_peers.png`.

### Шаг 4. Запуск минимального Event Correlator

```bash
.venv/bin/python scripts/analyze/run_correlator.py \
  --input data/processed/ripe_ris/ris_rrc00_20240115T000000Z_20240115T001000Z.parquet \
  --config experiments/configs/pilot_rrc00.yaml
```

Или с явными параметрами окна:

```bash
.venv/bin/python scripts/analyze/run_correlator.py \
  --input data/processed/ripe_ris/ris_rrc00_20240115T000000Z_20240115T001000Z.parquet \
  --window-type sliding \
  --window-size 10 \
  --step 5 \
  --grouping-key peer \
  --output-dir experiments/results/correlation
```

### Шаг 5. Запуск FRR/BMP testbed и контролируемых сценариев (Фаза B)

```bash
# 1. Подготовить директории прогона и поднять 4 FRR-узла + Go BMP Collector
mkdir -p data/raw/frr_bmp/pilot_bmp_01 data/processed/frr_bmp/pilot_bmp_01
HOST_UID=$(id -u) HOST_GID=$(id -g) BMP_RUN_ID=pilot_bmp_01 \
  docker compose -f testbed/docker-compose.yml up -d --build

# 2. Запустить серию сценариев с независимым журналом Ground Truth
.venv/bin/python testbed/scenarios/run_suite.py --run-id pilot_bmp_01 --seed 42

# 3. Остановить testbed (закрыть raw .bmpraw и collector_stats.json)
docker compose -f testbed/docker-compose.yml down

# 4. Нормализовать BMP-поток (source_type="bmp") и выполнить сверку E1 с Ground Truth
.venv/bin/python scripts/preprocess/normalize_bmp.py \
  --input data/processed/frr_bmp/pilot_bmp_01/decoded_bmp.jsonl \
  --raw-bmp data/raw/frr_bmp/pilot_bmp_01/session.bmpraw \
  --output-dir data/processed/frr_bmp/pilot_bmp_01 \
  --policy-view pre_policy --timestamp-mode collector_receive --format both

.venv/bin/python scripts/analyze/verify_bmp_vs_ground_truth.py \
  --normalized data/processed/frr_bmp/pilot_bmp_01/bmp_normalized.parquet \
  --ground-truth data/processed/frr_bmp/pilot_bmp_01/ground_truth.jsonl
```

### Шаг 6. Извлечение Observability-Aware признаков и сравнение окон E2 (Фаза C)

```bash
# Сравнение алгоритмов корреляции (fixed/sliding/idle_time/hybrid) против Ground Truth (E2)
.venv/bin/python scripts/analyze/evaluate_correlation.py \
  --input data/processed/frr_bmp/phase_b_live_01/bmp_normalized.parquet \
  --ground-truth data/processed/frr_bmp/phase_b_live_01/ground_truth.jsonl \
  --grouping-key global \
  --output-dir experiments/results/phase_b_live_01/e2_global

# Извлечение полного вектора признаков с масками доступности (работает для BMP и MRT)
.venv/bin/python scripts/preprocess/extract_features.py \
  --input data/processed/frr_bmp/phase_b_live_01/bmp_normalized.parquet \
  --output-dir experiments/results/phase_b_live_01/features \
  --window-type hybrid --window-size 10 --idle-timeout 2 --grouping-key global
```

### Шаг 7. Обучение моделей, калибровка, UNKNOWN и Observability-Aware TreeSHAP (Фаза D — E3/E8/E9)

```bash
# Сбор многораундового FRR/BMP датасета с разными seed и E8 compound UNKNOWN
.venv/bin/python testbed/scenarios/collect_dataset.py --run-id phase_d_dataset_01 --num-rounds 6 --include-e8-unknown 3

# Запуск полного сравнения моделей (E3), калибровки/UNKNOWN (E8) и XAI Faithfulness/Stability/MRT Audit (E9)
.venv/bin/python scripts/analyze/run_phase_d_experiments.py \
  --bmp-features data/processed/frr_bmp/phase_d_dataset_01/features_hybrid_2s_10s.parquet \
  --ground-truth data/processed/frr_bmp/phase_d_dataset_01/ground_truth.jsonl \
  --mrt-features experiments/results/pilot_rrc00_20240115_10m/features/hybrid_2s_10s_peer.parquet \
  --output-dir experiments/results/phase_d_e3_e8_e9
```

### Шаг 8. Запуск тестов (Go + Python)

```bash
go test -v ./...
.venv/bin/pytest -v
```

---

## Методологические ограничения

1. **Публичные потоки (RIPE RIS / RouteViews) не содержат подтверждённых причинных меток.** Обнаруженный всплеск (`observed burst`) является исключительно статистической характеристикой интенсивности UPDATE и **не доказывает** падение BGP-сессии, переподключение клиента или изменение политики.
2. **Неэквивалентность наблюдаемости BMP и MRT.** В MRT UPDATE отсутствует поле `peer_state`; оно хранится как `null` и указывается в `missing_fields`. Отсутствие `peer-down` в MRT не означает, что BGP-сессия не падала.
3. **Неподмена отсутствующих значений.** Все недоступные поля (включая `as_path` и `next_hop` для withdrawals) кодируются как `null`, никогда как `0` или `false`.
4. **Неизменность сырых данных.** Сырые архивы хранятся в `data/raw/`, не перезаписываются и не коммитятся в Git.
