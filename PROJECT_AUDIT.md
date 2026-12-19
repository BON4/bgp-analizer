# PROJECT_AUDIT.md — Аудит репозитория и окружения

Дата аудита: 2026-12-19  
Ветка / коммит на момент аудита: `main` (`caab0f4`)

---

## 1. Текущее состояние репозитория

На момент начала работ репозиторий содержит только документацию Development Pack:

- `AGENTS.md`
- `ARCHITECTURE.md`
- `DATASETS.md`
- `DECISIONS.md`
- `EXPERIMENTS.md`
- `README.md`
- `ROADMAP.md`
- `SPEC.md`
- `bgp_event_intelligence_poc_plan.md`

### Выявленные расхождения и отсутствующие артефакты

1. **Отсутствует `.gitignore`**, хотя он указан в `README.md`. Без него существует риск случайного коммита сырых MRT-архивов, `.venv` и больших результатов в Git (нарушение `AGENTS.md` п. 9).
2. **Отсутствует `configs/experiment.example.yaml`**, хотя файл упомянут в `README.md` и постановке задачи.
3. **Отсутствует исходный код, тесты, скрипты и манифесты зависимостей** (`pyproject.toml`, `requirements.txt`, `go.mod`).
4. **Различие в структуре директорий между `ARCHITECTURE.md` и этапом 1:** `ARCHITECTURE.md` предлагает Go/Python гибридную структуру (`cmd/`, `internal/`, `testbed/`, `ml/`), тогда как для этапа 1 (Data Exploration + прототип коррелятора) требуется модульная Python-структура `src/{bgp,ingestion,normalization,correlation,features,classification,metrics}`, `scripts/`, `tests/`, `data/`, `experiments/`. Решение: использовать `src/` для Python-конвейера этапа 1 с полной совместимостью JSONL/Parquet-схемы со структурой `NormalizedBGPRecord` из `SPEC.md`, оставив возможность добавить Go-компоненты (`cmd/`, `internal/`) и `testbed/` на фазе B/C.
5. **Уточнение схемы `NormalizedBGPRecord` (`SPEC.md` vs `AGENTS.md` п. 5):** В примере Go-структуры в `SPEC.md` поле `PeerASN` имеет тип `uint32` с `omitempty`. Для строгого соблюдения правила «отсутствующее поле — unknown/unavailable, не `0` и не `false`» в сериализованной модели (JSONL/Parquet) отсутствующие значения (`peer_asn`, `peer_address`, `peer_state`, `prefix`, `as_path`, `next_hop` и атрибуты) должны храниться как `null` и сопровождаться списком `observed_fields` (и/или маской доступности), не подменяясь `0` или `false`.

---

## 2. Аудит окружения и инструментов разработки

| Компонент | Статус | Версия / детали |
|---|---|---|
| ОС / ядро | Доступно | Linux Mint 21.3 (Ubuntu 22.04 base), kernel `6.8.0-106-generic x86_64` |
| CPU / RAM / Диск | Доступно | 12 CPU, 13.34 GiB RAM, 51 GiB свободно на `/home/bon/repos/bgp-analizer` |
| Git | Доступно | Ветка `main`, чистое рабочее дерево (`caab0f4`) |
| Python | Доступно | `Python 3.12.7` (pyenv), `pip 25.3`, `venv` работает |
| Go | Доступно | `go1.25.1 linux/amd64` (`/usr/local/go/bin/go`) |
| Docker Engine | Доступно | `Docker 29.3.1`, демон запущен и отвечает |
| Docker Compose | Доступно | `Docker Compose v5.1.1` (`docker compose`) |
| C/C++ тулчейн | Частично | Есть `gcc`, `g++`, `make`, `pkg-config`, `autoconf`, `automake`, `zlib.h`, `bzlib.h`; отсутствуют `libtool`, `libcurl-dev`, `libwandio-dev` |
| FRRouting (хост) | Не установлено | `vtysh`, `bgpd`, `zebra` отсутствуют; пакеты `frr` есть в `apt`, для фазы B рекомендуется Docker |
| CAIDA BGPStream (хост) | Не установлено | `bgpreader` и `libbgpstream` отсутствуют в системе и стандартных репозиториях `apt` |
| `pybgpstream` (PyPI) | Блокировано на хосте | На PyPI доступна `pybgpstream 2.0.2` (только source distribution `.tar.gz`); сборка в `.venv` падает с `fatal error: bgpstream_elem.h: No such file or directory` из-за отсутствия системной `libbgpstream-dev` |
| Сеть к RIPE RIS | Доступно | `https://data.ris.ripe.net/rrc00/` отвечает `HTTP/1.1 200 OK` |

### Python-зависимости в глобальном pyenv-окружении

В базовом Python-окружении установлены преимущественно GUI/web-инструменты (`requests`, `urllib3`, `PySide6`, `selenium`, `psutil`), но **отсутствуют** пакеты для анализа данных и тестирования: `pandas`, `pyarrow`, `numpy`, `matplotlib`, `pyyaml`, `pytest`, `scikit-learn`.

---

## 3. Проблемы окружения и ограничения

1. **Невозможность прямой сборки `pybgpstream` на хосте без изменения системы:**
   - `pybgpstream` является C-обёрткой над `libbgpstream` (`CAIDA/libbgpstream`), которая в свою очередь требует `libwandio-dev`, `libcurl-dev`, `libtool` и др.
   - В соответствии с требованием не устанавливать глобальные зависимости и не менять системную конфигурацию, системные пакеты на хост не устанавливаются.
   - **Решение:** использовать локальный Docker-образ (`docker/bgpstream.Dockerfile`), в котором изолированно собираются `libwandio`, `libbgpstream` (CAIDA BGPStream) и `pybgpstream` (Python-библиотека), что позволяет запускать настоящий CAIDA BGPStream на реальных MRT-файлах RIPE RIS без каких-либо изменений хоста. Код `src/ingestion/bgpstream_reader.py` при этом работает одинаково и в контейнере, и нативно при наличии `libbgpstream`.

2. **Изоляция Python-зависимостей:**
   - Для локальной разработки, загрузки данных, анализа, корреляции и тестов используется проектный `.venv` (исключён из Git).

3. **FRRouting отсутствует локально:**
   - На этапе 1 FRR не требуется. На этапе B рекомендуется запускать 2–4 узла FRR в Docker Compose (Docker 29.3.1 и Compose v5.1.1 уже готовы).

---

## 4. Недостающие компоненты (для этапа 1)

- `.gitignore` и `configs/experiment.example.yaml`
- Манифест Python-зависимостей (`pyproject.toml` / `requirements.txt`)
- Изолированный `docker/bgpstream.Dockerfile` для CAIDA BGPStream (`libbgpstream` + `pybgpstream`)
- Структура `src/`, `scripts/`, `tests/`, `data/`, `experiments/`
- Загрузчик исторических MRT UPDATE из RIPE RIS с сохранением provenance (URL, дата загрузки, SHA-256 checksum, размер, коллектор, временной диапазон)
- MRT Reader на базе CAIDA BGPStream (`pybgpstream`) с поддержкой `singlefile` (детерминированное чтение локальных сырых MRT-файлов) и `broker`
- Нормализованная модель BGP-записи (`NormalizedBGPRecord`), строго разделяющая `observed_fields` и `null` для отсутствующих атрибутов, с экспортом в JSONL и Parquet
- Инструменты первичного анализа (`scripts/analyze/` + `src/metrics/`): временные ряды UPDATE/A/W, уникальные prefixes/peers, inter-arrival time, bursts при нескольких порогах, prefix recurrence, изменения AS_PATH, графики и CSV/JSON-отчёты
- Минимальный `EventCorrelator` (`src/correlation/`) с fixed и sliding windows, настраиваемым `window_size`, группировкой по `peer` (и опционально `global`/`collector`/`combined`), подсчётом UPDATE/announcements/withdrawals/unique prefixes и детерминированной обработкой
- Unit- и integration-тесты (`tests/unit/`, `tests/integration/`)

---

## 5. Рекомендуемые следующие действия

1. Создать `.gitignore`, `pyproject.toml`, `requirements.txt` и `configs/experiment.example.yaml`.
2. Зафиксировать архитектурные уточнения этапа 1 в `DECISIONS.md` со статусом `proposed`.
3. Развернуть структуру каталогов `src/`, `scripts/`, `tests/`, `data/`, `experiments/`, `docker/`.
4. Реализовать загрузчик RIPE RIS, `BGPStreamMRTReader`, нормализацию в JSONL/Parquet и provenance-манифест.
5. Собрать изолированный Docker-образ CAIDA BGPStream и проверить чтение реального пилотного среза RIPE RIS (например, 15–30 минут / несколько 5-минутных файлов `updates.*.gz` с `rrc00`).
6. Реализовать модуль первичного анализа и минимальный Event Correlator (fixed + sliding windows) с полным набором тестов.
7. Выполнить пилотный прогон на реальных данных RIPE RIS, сформировать отчёты и графики, обновить `README.md`.
