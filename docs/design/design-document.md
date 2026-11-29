# Проектный документ информационной системы «Оптимизатор ЦОД»

| Параметр | Значение |
|---|---|
| Название системы | Игровая обучающая информационная система «Оптимизатор ЦОД» |
| Дисциплина | Проектирование информационных систем (ПрИС), сопряжённый проект с «Методы оптимизации» |
| Автор | Вазири Могим Мохаммад Хоссейн, группа K3340 |
| Версия документа | 1.0 (29.11.2026) |
| Смежная документация | [Этапы а–ж по МетОпт](../../README.md), [Реализация приложения](../../app/README.md) |

---

## 1. Идея, цель и бизнес-контекст

**Elevator Pitch.** «Оптимизатор ЦОД» — веб-ориентированная игровая обучающая информационная система, которая соединяет строгий расчётный движок оптимизации (генетический алгоритм, двухфазный симплекс-метод и метод ломаных Пиявского–Шуберта) с интерактивными пошаговыми тренажёрами и соревновательным режимом планирования вычислительного центра. В отличие от академических «чёрных ящиков» и чисто развлекательных симуляторов, система обучает пользователя механике каждого метода оптимизации, мгновенно разбирает математические ошибки и количественно сравнивает ручное решение человека с доказанным глобальным оптимумом.

**Решаемая проблема:** студенты технических специальностей и начинающие инженеры инфраструктуры испытывают разрыв между формальными формулами методов оптимизации и практическим проектированием вычислительных мощностей при случайном спросе.

**Цели проекта (SMART):**
1. Обеспечить прохождение трёх интерактивных учебных уровней (симплекс-метод, метод ломаных, комплексное планирование ЦОД) со временем отклика расчётного API не более 2,0 с.
2. Гарантировать 100% соответствие ограничений в веб-интерфейсе математической модели (таблица прослеживаемости `C1–C7`) и расхождение собственного симплекс-решателя с эталоном `< 1e-6`.
3. Обеспечить воспроизводимость расчётов (`seed`) и экспорт полного журнала оптимизации в JSON для защиты и аудита.

---

## 2. Заинтересованные стороны и роли пользователей

| Роль / Стейкхолдер | Цели и интересы | Сценарии взаимодействия с ИС |
|---|---|---|
| **Студент / Игрок** | Понять симплекс-метод, метод ломаных и ГА на практике; набрать высокий балл в соревновании с алгоритмом | Проходит уровни 1–3, получает подсказки, сравнивает свой парк ЦОД с алгоритмом |
| **Преподаватель (МетОпт / ПрИС)** | Проверить корректность математической модели, качество кода, воспроизводимость и методическую ценность игры | Запускает CLI/веб-систему, проверяет тесты `pytest`, анализирует журнал расчёта и проектную документацию |
| **Инженер / Архитектор ЦОД** | Оценить состав серверного парка, риск пиковых нагрузок (Minimax vs $\mathbb{E}[F]$) и чувствительность к бюджету | Загружает JSON-профиль ЦОД через CLI, получает разбивку CAPEX/OPEX/SLA и графики |
| **Администратор / Разработчик** | Поддерживать модульность, расширять библиотеку методов оптимизации и обеспечивать стабильность | Добавляет новые классы-наследники `BaseOptimizer`, запускает регрессионный набор `pytest` |

---

## 3. Функциональные и нефункциональные требования

### Функциональные требования (FR)
- **FR-01:** Загрузка и строгая валидация постановки задачи ЦОД в формате JSON с перечнем всех нарушений до запуска расчёта.
- **FR-02:** Интерактивный тренажёр Уровня 1 (симплекс-метод): выбор разрешающей ячейки, диагностика неверного столбца (оценка $\Delta_j \ge 0$) и неверной строки (нарушение минимального симплекс-отношения), выдача подсказок.
- **FR-03:** Интерактивный тренажёр Уровня 2 (метод ломаных): отрисовка $g(\theta)$ и нижней ломаной на Canvas, проверка попадания клика в интервал минимальной миноранты, автошаг алгоритма.
- **FR-04:** Комплексный симулятор Уровня 3 («Архитектор ЦОД»): настройка парка $(n_1..n_4)$, режима случайности (`expected`/`minimax`/`mean`) и порога $\theta$, проверка ограничений `C1–C7` в реальном времени.
- **FR-05:** Запуск трёхэтапного решателя (ГА + Симплекс + Пиявский–Шуберт) по запросу пользователя и расчёт разрыва игрока от оптимума (%) и итоговой оценки (0–100 баллов).
- **FR-06:** Консольный пакетный режим (`src.cli`) с сохранением полного JSON-журнала расчёта и скрипт воспроизводимых экспериментов (`src.experiments`).

### Нефункциональные требования (NFR)
- **NFR-01 (Производительность):** отклик `/api/evaluate` $\le 150$ мс; полный расчёт `/api/solve` (ГА + ЛП + Ломаные) $\le 2{,}5$ с на стандартном ПК.
- **NFR-02 (Воспроизводимость):** полная детерминированность результатов при одинаковом `seed`.
- **NFR-03 (Автономность и переносимость):** веб-сервер работает на стандартной библиотеке Python (`http.server`) без внешних СУБД и тяжёлых фреймворков; поддерживаются Windows/Linux/macOS.
- **NFR-04 (Сопровождаемость):** все методы реализуют общий абстрактный интерфейс `BaseOptimizer.solve(problem, params)`.
- **NFR-05 (Точность):** расхождение собственного симплекс-решателя с `scipy.optimize.linprog` не превышает $10^{-6}$.

### Матрица прослеживаемости требований

| Требование | Модуль реализации | Тест / Проверка | Раздел МетОпт |
|---|---|---|---|
| FR-01 | `src/validator.py`, `src/models.py` | `test_validator_rejects_broken_inputs` | Этап а, д |
| FR-02 | `static/index.html` (Level 1), `src/simplex.py` | `test_simplex_matches_scipy_small_hand_example` | Этап в, г, д |
| FR-03 | `static/index.html` (Level 2), `src/piyavskii.py` | `test_piyavskii_finds_global_minimum_of_multimodal_function` | Этап в, г, д |
| FR-04 | `src/web_game.py` (`/api/evaluate`), `static/index.html` | Smoke-тест HTTP API + `C1–C7` | Этап б, д |
| FR-05 | `src/orchestrator.py`, `src/web_game.py` (`/api/solve`) | `test_full_pipeline_reproducibility_and_feasibility` | Этап в, д, е |
| FR-06 | `src/cli.py`, `src/experiments.py` | `pytest -v` + CLI demo + `experiments_summary.json` | Этап д, е |
| NFR-01..05 | Вся кодовая база `app/src/` | Профилирование (`1,34 с`), `abs_diff = 0.0` | Этап в, д, е |

---

## 4. Связь с математической моделью МетОпт

Информационная система является программной реализацией и обучающей надстройкой над трёхуровневой моделью задачи № 2 (подробно описана в [docs/02_formulation.md](../02_formulation.md) и [docs/03_solution_scheme.md](../03_solution_scheme.md)):
- **Слой сущностей (`models.py`)** напрямую отображает параметры $(c_i, e_i^{\text{idle}}, e_i^{\text{dyn}}, \mu_i, u_i, n_i^{\max}, B, U_{\max}, \eta_{\max}, p_{\text{sla}}, \Lambda, \theta)$.
- **Единый расчётный конвейер (`orchestrator.py`)** используется как консольным CLI, так и веб-игрой (`/api/solve`, `/api/evaluate`), что исключает расхождение между «игровой» и «научной» математикой.
- Цель игрока в Уровне 3 (набрать 100 баллов и минимизировать TCO при соблюдении `C1–C7`) тождественна целевой функции $F(n, x, s, \theta)$.

---

## 5. Бизнес-процессы (AS-IS и TO-BE)

### Процесс AS-IS (традиционное ручное обучение и планирование)

```mermaid
flowchart LR
    A["Получение текстовой задачи ЦОД"] --> B["Ручной расчёт в Excel / на бумаге"]
    B --> C{"Проверка ограничений и случайных пиков"}
    C -->|"Ошибки не видны сразу"| D["Неоптимальный парк (часто под средний спрос)"]
    D --> E["Задержка обратной связи от преподавателя (дни)"]
```

### Процесс TO-BE (в ИС «Оптимизатор ЦОД»)

```mermaid
flowchart LR
    A["Выбор уровня (1: Симплекс / 2: Ломаные / 3: ЦОД)"] --> B["Интерактивное действие игрока в веб-UI"]
    B --> C["Валидация и мгновенный расчёт в Python API"]
    C --> D{"Нарушение правил метода или ОДР?"}
    D -->|"Да"| E["Объяснение ошибки + подсказка"] --> B
    D -->|"Нет"| F["Сравнение с трёхэтапным оптимумом (ГА+ЛП+Лом)"]
    F --> G["Оценка 0..100, разбивка TCO и экспорт JSON"]
```

### Сравнение показателей до и после внедрения (AS-IS vs TO-BE)

| Метрика процесса | AS-IS (ручной расчёт) | TO-BE (ИС «Оптимизатор ЦОД») | Эффект |
|---|---|---|---|
| Время оценки одного варианта парка ЦОД | 15–30 мин | `< 0,15 с` | Ускорение > 6 000× |
| Время поиска глобального оптимума по 200 сценариям | Недоступно вручную | `1,34 с` | Точность 100% (подтверждено полным перебором) |
| Задержка обратной связи по ошибкам в симплексе | 1–7 дней (проверка ДЗ) | Мгновенно (`< 10 мс`) | Немедленная коррекция понимания |
| Риск пропустить ограничение бюджета/стоек | Высокий | `0%` (автопроверка `C1–C7`) | Полная прослеживаемость |

---

## 6. Архитектура системы (модель C4, уровни 1–4)

### Уровень 1 — Context (Контекст системы)

```mermaid
flowchart TB
    Student["Студент / Игрок\n(Браузер)"] -->|"HTTP / JSON: обучение и игра"| Sys["ИС «Оптимизатор ЦОД»\n(Web Game + CLI Solver)"]
    Engineer["Преподаватель / Инженер\n(Терминал)"] -->|"CLI + JSON-файлы"| Sys
    Sys -->|"JSON-журналы, PNG-графики"| FS["Файловая система\n(app/data, docs/diagrams)"]
```

### Уровень 2 — Containers (Контейнеры)

```mermaid
flowchart LR
    SPA["Web SPA\n(HTML5 / CSS3 / JS Canvas)\napp/static/index.html"] <-->|"REST JSON\n(127.0.0.1:8050)"| API["HTTP Game Server\n(Python ThreadingHTTPServer)\napp/src/web_game.py"]
    CLI["CLI Runner & Experiments\n(src/cli.py, src/experiments.py)"] --> Core["Optimization Core\n(Python + NumPy)\nmodels, validator, orchestrator"]
    API --> Core
    Core --> Storage["JSON Data & Logs\n(app/data/*.json)"]
```

### Уровень 3 — Components (Компоненты ядра `app/src/`)

```mermaid
flowchart TB
    Val["validator.py\nВалидация JSON и модели"] --> Orch["orchestrator.py\nDataCenterOptimizationSystem"]
    Dem["demand.py\nГенератор сценариев Λ"] --> Orch
    Orch --> GA["genetic.py\nGeneticServerOptimizer"]
    GA -->|"оценка каждой особи"| Simp["simplex.py\nTwoPhaseSimplexOptimizer"]
    Orch -->|"контрольный расчёт"| Simp
    Orch --> Piy["piyavskii.py\nPiyavskiiOptimizer"]
    Mod["models.py\nBaseOptimizer, DataCenterProblem"] -.-> GA & Simp & Piy & Orch
```

### Уровень 4 — Code (Ключевые классы и контракты)
Все три решателя (`TwoPhaseSimplexOptimizer`, `GeneticServerOptimizer`, `PiyavskiiOptimizer`) и композитный оркестратор (`DataCenterOptimizationSystem`) наследуют абстрактный класс `BaseOptimizer` с единым методом `solve(problem, params) -> OptimizationResult`, возвращающим стандартизированный датакласс с полями `objective_value`, `variables`, `feasible`, `iterations`, `runtime_sec`, `constraints`, `history`, `metadata`.

---

## 7. UML-диаграммы (2 структурные и 2 поведенческие)

### Структурная диаграмма 1 — Диаграмма классов (Class Diagram)

```mermaid
classDiagram
    class BaseOptimizer {
        <<abstract>>
        +str name
        +solve(problem, params) OptimizationResult
    }
    class TwoPhaseSimplexOptimizer {
        +float tol
        +int max_iter
        +solve(problem: LinearProgram, params) OptimizationResult
    }
    class GeneticServerOptimizer {
        +TwoPhaseSimplexOptimizer simplex
        +evaluate_configuration(counts, problem, scenarios, weights) dict
        +solve(problem: DataCenterProblem, params) OptimizationResult
    }
    class PiyavskiiOptimizer {
        +float eps
        +int max_iter
        +estimate_lipschitz(func, a, b) float
        +solve(problem: OneDimLipschitzProblem, params) OptimizationResult
    }
    class DataCenterOptimizationSystem {
        +TwoPhaseSimplexOptimizer simplex
        +GeneticServerOptimizer ga
        +PiyavskiiOptimizer piyavskii
        +solve(problem: DataCenterProblem, params) OptimizationResult
    }
    class DataCenterProblem {
        +float budget
        +int max_rack_units
        +str risk_mode
        +Tuple~ServerType~ servers
        +DemandModel demand
        +ReserveConfig reserve
    }
    BaseOptimizer <|-- TwoPhaseSimplexOptimizer
    BaseOptimizer <|-- GeneticServerOptimizer
    BaseOptimizer <|-- PiyavskiiOptimizer
    BaseOptimizer <|-- DataCenterOptimizationSystem
    DataCenterOptimizationSystem *-- TwoPhaseSimplexOptimizer
    DataCenterOptimizationSystem *-- GeneticServerOptimizer
    DataCenterOptimizationSystem *-- PiyavskiiOptimizer
    DataCenterOptimizationSystem ..> DataCenterProblem : uses
```

### Структурная диаграмма 2 — Диаграмма развёртывания (Deployment Diagram)

```mermaid
flowchart TB
    subgraph Host["Рабочая станция пользователя (Windows / Linux / macOS)"]
        subgraph Browser["Веб-браузер (Chrome / Edge / Firefox)"]
            UI["SPA «Оптимизатор ЦОД»\n(index.html + Canvas)"]
        end
        subgraph Runtime["Среда Python 3.10+ (venv / conda)"]
            Srv["web_game.py\nTCP 127.0.0.1:8050"]
            CliApp["cli.py / experiments.py / pytest"]
            CoreLib["src/* (NumPy, Matplotlib)"]
        end
        Disk[("Локальный диск\napp/data/*.json\ndocs/diagrams/*.png")]
    end
    UI <-->|"HTTP/1.1 JSON"| Srv
    Srv --> CoreLib
    CliApp --> CoreLib
    CoreLib <--> Disk
```

### Поведенческая диаграмма 1 — Диаграмма последовательности (Sequence Diagram: сценарий `/api/solve`)

```mermaid
sequenceDiagram
    actor Player as Игрок (Браузер)
    participant API as web_game.py
    participant Val as validator.py
    participant Orch as DataCenterOptimizationSystem
    participant GA as GeneticServerOptimizer
    participant LP as TwoPhaseSimplexOptimizer
    participant Piy as PiyavskiiOptimizer

    Player->>API: POST /api/solve {risk_mode, player_n, player_theta, seed}
    API->>Val: validate_problem(problem)
    Val-->>API: OK
    API->>Orch: solve(problem, params)
    Orch->>GA: solve(problem, params)
    loop Поколения g = 1..G_max (с кэшем конфигураций)
        GA->>LP: solve(LinearProgram для n и сценариев Λ)
        LP-->>GA: dyn_opex, sla_penalty, x*
    end
    GA-->>Orch: n*, cost_breakdown, history
    Orch->>Piy: solve(OneDimLipschitzProblem g(theta))
    Piy-->>Orch: theta*, reserve_loss, sawtooth
    Orch-->>API: OptimizationResult
    API->>API: Расчёт player_score (0..100) и gap_percent
    API-->>Player: 200 OK JSON (оптимум + сравнение с игроком)
```

### Поведенческая диаграмма 2 — Диаграмма состояний (State Diagram: учебная сессия уровня)

```mermaid
stateDiagram-v2
    [*] --> LevelSelected : Выбор уровня (1/2/3)
    LevelSelected --> EditingPlan : Ввод шага / настройка парка
    EditingPlan --> Validating : Отправка действия
    Validating --> ErrorFeedback : Нарушение правил метода или C1–C7
    ErrorFeedback --> EditingPlan : Исправление с подсказкой
    Validating --> ValidStep : Шаг / план допустим
    ValidStep --> EditingPlan : Нужны ещё итерации (уровни 1–2)
    ValidStep --> ComparingWithAlgo : Запрос сравнения (уровень 3) / оптимум достигнут
    ComparingWithAlgo --> Completed : Выставление оценки и разбор метрик
    Completed --> [*] : Переход к следующему уровню / сброс
```

---

## 8. Модель данных, API и интерфейс пользователя

### Сущности и JSON-схема обмена
- Входная сущность `DataCenterProblem` включает вложенные структуры `ServerType[]`, `DemandModel` и `ReserveConfig` (полная таблица типов, единиц измерения и ограничений приведена в [`app/README.md`](../../app/README.md)).
- Выходная сущность `OptimizationResult` содержит `method_name`, `objective_value`, `variables`, `feasible`, `iterations`, `runtime_sec`, `constraints[]`, `history[]`, `metadata`.

### Спецификация REST API (`src/web_game.py`)

| Метод и маршрут | Назначение | Тело запроса (JSON) | Успешный ответ (200 OK) | Ошибки |
|---|---|---|---|---|
| `GET /` | Отдача веб-интерфейса SPA | — | `text/html` (`static/index.html`) | `404` |
| `GET /api/problem` | Получение базовой постановки ЦОД | — | `{"problem": DataCenterProblem}` | `500` |
| `POST /api/evaluate` | Мгновенная оценка плана игрока | `{"n": [int..], "theta": float, "risk_mode": str}` | `feasible, violations[], capex, racks_used, sla_penalty, reserve_loss, total_cost` | `400` (ValidationError) |
| `POST /api/solve` | Запуск 3-этапного решателя и сравнение | `{"risk_mode": str, "player_n": [...], "player_theta": float, "seed": int}` | `OptimizationResult + comparison {gap_percent, player_score}` | `400`, `500` |
| `POST /api/piyavskii_curve` | Данные кривой $g(\theta)$ и константы $L$ для Уровня 2 | `{"n": [int..], "seed": int}` | `a, b, L, grid_x[], grid_y[], opt_theta, opt_val` | `400`, `500` |

### Прототип экранной формы (UI Wireframe, Уровень 3)

```text
+----------------------------------------------------------------------------------+
| Оптимизатор ЦОД — Игровая обучающая система                                      |
| [Уровень 1: Симплекс]  [Уровень 2: Метод ломаных]  [*Уровень 3: Архитектор ЦОД*] |
+----------------------------------------+-----------------------------------------+
| НАСТРОЙКА ПАРКА СЕРВЕРОВ               | ПОКАЗАТЕЛИ ПЛАНА VS АЛГОРИТМ            |
| Режим спроса: [Мат. ожидание E[F] v]   | [Ваш F: 5591] [Бюджет: 4130/4600]       |
| Эконом 1U     [----o--------]  0 шт.   | [Стойки: 9/14] [Штраф SLA: 447.2]       |
| Стандарт 1U   [---o---------]  1 шт.   |                                         |
| Вычислит. 2U  [----o--------]  1 шт.   | РЕЗУЛЬТАТ ТРЁХЭТАПНОГО АЛГОРИТМА        |
| ARM 1U        [------------o]  6 шт.   | [Оптимум F*: 5588.1] [Разрыв: +0.05%]   |
| Порог θ       [---------o---]  0.82    | [Оценка: 100 / 100]  [θ*: 0.8257]       |
| [Сравнить с алгоритмом] [Пересчитать]  | (OK) Оптимальный парк: S2=1, S3=1, S4=6 |
+----------------------------------------+-----------------------------------------+
```

---

## 9. Качество, план тестирования и критерии приёмки

| Уровень тестирования | Инструмент / Файл | Что проверяется | Критерий приёмки |
|---|---|---|---|
| Модульные тесты (Unit) | `pytest` (`app/tests/test_solvers.py`) | Симплекс vs ручной пример и `scipy.optimize.linprog`, дефицит, несовместность, метод ломаных, валидатор | 100% тестов пройдены, расхождение ЛП `< 1e-6` |
| Интеграционные тесты | `test_full_pipeline_reproducibility_and_feasibility`, `test_minimax_requires_at_least_as_much_capacity_as_mean` | Связка ГА + Симплекс + Пиявский–Шуберт, воспроизводимость по `seed`, монотонность Minimax vs Mean | Побитовое совпадение при одинаковом `seed`, `feasible == True` |
| Верификация глобальности | `src/experiments.py::exhaustive_verify` | Полный перебор всех 716 допустимых конфигураций | Совпадение `n*` ГА с глобальным оптимумом |
| API / UI Smoke-тест | Автоматический HTTP-запрос к `web_game.py` | Отдача SPA `200 OK`, расчёт `/api/solve`, корректный `player_score` | `HTTP 200`, `player_score == 100` на эталонном входе |

---

## 10. Реестр рисков и меры минимизации

| № | Риск | Вероятность | Влияние | Мера снижения (митигации) |
|---|---|---|---|---|
| R1 | Зацикливание собственного симплекс-метода на вырожденных задачах ($n_i=0$) | Средняя | Высокое | Применено правило Блэнда; добавлен тест `test_simplex_handles_deficit_and_zero_server_counts` |
| R2 | Нарушение условия Липшица из-за ступенчатой функции активации резерва | Средняя | Среднее | Введена гладкая полоса гистерезиса $\pm 4\%$ и адаптивная перепроверка $L$ в цикле |
| R3 | Долгий отклик веб-интерфейса при вызове `/api/solve` | Средняя | Среднее | Кэширование уникальных конфигураций в ГА и 25-стратная аппроксимация на этапе эволюции (итого 1,34 с) |
| R4 | Некорректные пользовательские JSON-файлы в CLI | Высокая | Среднее | Предварительная двухступенчатая валидация (`validate_raw_dict` + `validate_problem`) с кодом выхода `3` |
| R5 | Разночтения между математической моделью в отчёте и кодом | Низкая | Высокое | Единая таблица прослеживаемости `C1–C7` и генерация всех цифр отчёта скриптом `experiments.py` |

---

## 11. План реализации и вехи

| Этап | Содержание работ | Артефакт | Статус |
|---|---|---|---|
| Веха 1 | Анализ предметной области и формализация математической модели | `docs/01_analysis.md`, `docs/02_formulation.md` | Выполнено |
| Веха 2 | Декомпозиция, обоснование методов и схемы по ГОСТ 19.701-90 | `docs/03_solution_scheme.md`, `docs/04_algorithm.md`, `docs/diagrams/*` | Выполнено |
| Веха 3 | Разработка ядра решателей (`simplex`, `genetic`, `piyavskii`, `orchestrator`) и тестов | `app/src/*`, `app/tests/test_solvers.py` | Выполнено |
| Веха 4 | Разработка веб-игры (уровни 1–3) и проведение вычислительных экспериментов | `app/src/web_game.py`, `app/static/index.html`, `docs/05_example.md` | Выполнено |
| Веха 5 | Финальная рефлексия, проектный документ ПрИС и подготовка к защите | `docs/06_conclusion.md`, `docs/design/design-document.md` | Выполнено |

---

## 12. Глоссарий и источники

- **TCO (Total Cost of Ownership)** — совокупная стоимость владения оборудованием (CAPEX + OPEX + штрафы SLA + издержки резервирования).
- **ОДР (Область допустимых решений)** — множество векторов переменных, удовлетворяющих всем жёстким ограничениям `C1–C7`.
- **SLA (Service Level Agreement)** — соглашение об уровне обслуживания, задающее финансовый штраф $p_{\text{sla}}$ за необслуженную нагрузку.
- **Миноранта (нижняя ломаная)** — кусочно-линейная нижняя оценка Липшицевой функции $g(\theta)$ в методе Пиявского–Шуберта.
- **Источники:** ГОСТ 19.701-90 «ЕСПД. Схемы алгоритмов, программ, данных и систем»; методические материалы курса «Методы оптимизации» (Университет ИТМО, 2026); документация по проектированию ИС и нотациям C4 / UML / BPMN 2.0.
