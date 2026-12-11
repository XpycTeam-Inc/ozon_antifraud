# OZON Антифрод и аномалии заказов

Система выявления мошенничества и аномалий в заказах на базе трёхуровневого пайплайна:

```text
Rules (бизнес-правила)  ──▶  ML (multiclass, 6 классов)  ──▶  Anomaly (Isolation Forest)
```

---

## Главные правила проекта

- **Строго `multiclass` (6 классов)** — бинарный классификатор (`fraud / not_fraud`) запрещён.
- **Только Point-in-Time (PIT):** все признаки считаются строго по событиям **до момента заказа** (`event_time < T`).
- **Только хэши:** IP и устройства передаются исключительно как `ip_hash` и `device_hash`.
- **Никакого единого `trust_score`:** на API и в UI выводятся только атомарные компоненты и причины (`reasons`).
- **Честная разметка `fault_side`:** инциденты по вине ПВЗ или продавца (`pvz` / `seller`) не снижают клиентскую долю выкупа.
- **Аномалии не выдумывают схему:** при срабатывании только слоя `anomaly` поле `scheme_type = null`.

### Таксономия классов (`src/models/class_mapping.py`)

| Класс (`scheme_type`) | Описание | Приоритет ревью |
|---|---|---|
| `normal` | Обычный заказ без признаков фрода | `none` |
| `repeat_after_ban` | Новый аккаунт после бана с тем же IP/устройством/товаром | `high` |
| `parcel_substitution` | Подмена товара при вскрытии | `high` |
| `empty_parcel` | Пустая посылка | `medium` |
| `serial_refusal_nonbuyout` | Серийные отказы или невыкупы | `medium` |
| `other_fraud` | Другие подозрительные схемы | `low` |

---

## Структура репозитория

```text
ozon_antifraud/
├── .github/
│   ├── workflows/
│   │   ├── ci.yml                  # CI: ruff, pytest, docker compose build
│   │   └── project-automation.yml  # Автоматика доски Ozon_antifraud и Blocked-задач
│   ├── CODEOWNERS                  # Автоназначение ревьюеров по зонам ответственности
│   └── pull_request_template.md    # Шаблон PR с Closes #N и чек-листом
├── configs/                        # YAML-конфиги моделей (LR, RF, LightGBM)
├── dashboard/                      # Streamlit-дашборд (в разработке)
├── data/                           # Локальные данные и SQLite БД ревью (в .gitignore)
├── docker/                         # Dockerfile.api и Dockerfile.dashboard
├── docs/                           # Контракты, допущения, словарь данных, метрики
├── scripts/                        # CLI-скрипты обучения и запуска
├── src/
│   ├── api/                        # FastAPI-приложение, Pydantic-схемы, логирование
│   ├── core/                       # Версии артефактов для API-контракта
│   ├── data/                       # Feature engineering (единый для обучения и API)
│   ├── explanations/               # SHAP-объяснения (Top-3–5 причин)
│   ├── models/                     # Обучение, оценка, реестр, инференс, Isolation Forest
│   └── rules/                      # Движок детерминированных правил
├── tests/                          # Unit, контрактные и E2E тесты (pytest)
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Быстрый старт (разработка и запуск)

### 1. Локальное окружение (Python >= 3.10)

```bash
python -m venv .venv
# Linux / WSL / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Основные команды (`Makefile`)

```bash
make check       # Линтер (ruff) + все тесты (pytest)
make lint        # Только ruff check src/ scripts/ tests/
make test        # Только pytest tests/ -v
make train       # Обучить baseline LogisticRegression
make train-all   # Обучить LR, RandomForest и LightGBM
make anomaly     # Обучить Isolation Forest детектор аномалий
make build       # Собрать Docker-образы
make up          # Поднять сервисы в фоне (docker compose up -d)
make down        # Остановить сервисы
```

### 3. Локальный запуск FastAPI без Docker

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

После запуска документация Swagger доступна по адресу `http://localhost:8000/docs`.

Основные эндпоинты:
- `GET /health` — проверка состояния и версий артефактов
- `POST /predict` — оценка заказа (`rules -> ml -> anomaly`)
- `POST /review` — сохранение вердикта проверяющего (`verdict`, `fault_side`, `scheme_type`)
- `GET /review/history` — история сохранённых проверок
- `GET /queue` — очередь заказов на проверку
- `GET /metrics` — сводные метрики

### 4. Демо

Сценарий показа целиком (подготовка артефактов, подъём стека, предсказание, разметка в дашборде, страница метрик) — в [docs/demo_script.md](docs/demo_script.md). Сервисы, переменные окружения и запуск без Docker — в [docs/deployment.md](docs/deployment.md).

---

## Как команде работать с ветками, доской и автоматизацией

### 1. Система веток

- **`main`** — стабильная ветка для сдачи и демо. Прямые коммиты запрещены, сюда попадает только проверенный код из `dev` (за исключением системных workflow).
- **`dev`** — главная интеграционная ветка команды. Всегда должна оставаться зелёной в CI.
- **Рабочие ветки** создаются **только от свежего `dev`**:
  - `feat/<роль>-<кратко>` — новая функциональность (например: `feat/ui-skeleton`, `feat/de-fix-leakage`)
  - `fix/<кратко>` — исправления багов (например: `fix/backend-rules`)
  - `docs/<кратко>` — документация и контракты

> Общие контракты (`src/data/feature_engineering.py`, `src/api/schemas.py`, `src/models/class_mapping.py`) меняются согласованно — код, тесты и документация обновляются в одном PR, а GitHub автоматически позовёт владельцев из `.github/CODEOWNERS`.

---

### 2. Ежедневный цикл работы с задачей (Issues + Kanban + Roadmap)

Все задачи ведутся в **Issues** и отображаются на доске **`Ozon_antifraud`** (вкладки `Backlog`, `Priority board`, `Team items`, `Roadmap`).

1. **Выбери задачу в колонке `Ready`:**
   - Бери задачу **без метки `Blocked`** (задачи с меткой `Blocked` ждут закрытия других Issues).
   - Переведи карточку в **`In progress`** (и при необходимости назначь себя в `Assignees`).

2. **Создай ветку от актуального `dev`:**
   ```bash
   git checkout dev
   git pull origin dev
   git checkout -b feat/<роль>-<задача>
   ```

3. **Напиши код и проверь до пуша:**
   ```bash
   make check
   ```
   *(должны пройти и `ruff`, и `pytest`).*

4. **Запушь ветку и открой Pull Request в `dev`:**
   - В шаблоне PR обязательно заполни строку **`Closes #<номер_issue>`** (например: `Closes #23`).
   - Сразу после открытия PR автоматика сама переведёт задачу в **`In review`** (или в **`In progress`**, если PR открыт как Draft).
   - Убедись, что CI (`ruff`, `pytest`, `docker compose build`) стал зелёным.

5. **Merge и авторазблокировка зависимостей:**
   - После апрува и merge PR в `dev` Issue автоматически закроется и карточка уедет в **`Done`**.
   - **Автоматизация `Project Automation`** проверит все задачи с меткой `Blocked`: если все задачи из их строки `Depends on: #...` уже закрыты, бот **сам снимет метку `Blocked`**, переведёт карточку в **`Ready`** и тегнет исполнителя комментарием.

---

### 3. Как оформлять новые зависимые задачи

Если создаёшь новый Issue, который нельзя начинать до завершения других задач:
1. Поставь ему лейбл **`Blocked`**.
2. В самом верху описания Issue добавь строку:
   ```markdown
   Depends on: #19, #20
   ```
3. Укажи `Milestone` (`M1`–`M6`) и при необходимости `Start date` / `Target date` — тогда задача сразу появится на вкладке **`Roadmap`**.

---

### 4. Этапы проекта (`Milestones`)

- **`M1`** — Старт, контракты и скелеты
- **`M2`** — Заморозка контрактов, CI и моки
- **`M3`** — MVP на синтетике в Docker
- **`M4`** — Боевая интеграция и E2E
- **`M5`** — Финализация данных, SHAP и приёмка качества
- **`M6`** — Feature Freeze и подготовка к демо
