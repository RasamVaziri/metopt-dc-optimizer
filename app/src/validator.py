"""Валидация входных данных задачи ЦОД с диагностическими сообщениями об ошибках."""

from __future__ import annotations

from typing import Any, Dict, List
from .models import DataCenterProblem


class ValidationError(ValueError):
    """Исключение, содержащее полный список нарушений входных данных."""

    def __init__(self, errors: List[str]):
        self.errors = errors
        msg = "Ошибка валидации входных данных:\n" + "\n".join(f"  - {e}" for e in errors)
        super().__init__(msg)


REQUIRED_TOP_KEYS = (
    "horizon_months",
    "budget",
    "max_rack_units",
    "sla_penalty_per_unit_month",
    "servers",
    "demand",
)

REQUIRED_SERVER_KEYS = (
    "server_id",
    "name",
    "capex",
    "idle_opex_month",
    "dyn_opex_month",
    "capacity",
    "rack_units",
    "max_count",
)

REQUIRED_DEMAND_KEYS = ("mean", "std", "min_demand", "max_demand")


def validate_raw_dict(data: Dict[str, Any]) -> None:
    """Проверка структуры словаря JSON до конструирования модели."""
    errors: List[str] = []
    if not isinstance(data, dict):
        raise ValidationError(["Корневой элемент JSON должен быть объектом (dict)."])

    for key in REQUIRED_TOP_KEYS:
        if key not in data:
            errors.append(f"Отсутствует обязательное поле '{key}'.")

    if "servers" in data:
        if not isinstance(data["servers"], list) or len(data["servers"]) == 0:
            errors.append("Поле 'servers' должно быть непустым списком типов серверов.")
        else:
            seen_ids = set()
            for idx, s in enumerate(data["servers"]):
                if not isinstance(s, dict):
                    errors.append(f"Элемент servers[{idx}] должен быть объектом.")
                    continue
                for sk in REQUIRED_SERVER_KEYS:
                    if sk not in s:
                        errors.append(f"В servers[{idx}] отсутствует поле '{sk}'.")
                sid = s.get("server_id")
                if sid in seen_ids:
                    errors.append(f"Дублирующийся идентификатор сервера '{sid}'.")
                seen_ids.add(sid)

    if "demand" in data:
        if not isinstance(data["demand"], dict):
            errors.append("Поле 'demand' должно быть объектом.")
        else:
            for dk in REQUIRED_DEMAND_KEYS:
                if dk not in data["demand"]:
                    errors.append(f"В demand отсутствует поле '{dk}'.")

    if errors:
        raise ValidationError(errors)


def validate_problem(problem: DataCenterProblem) -> None:
    """Проверка физических, экономических и математических условий корректности постановки."""
    errors: List[str] = []

    if problem.horizon_months <= 0:
        errors.append(f"Горизонт планирования T={problem.horizon_months} должен быть > 0 мес.")
    if problem.budget <= 0:
        errors.append(f"Бюджет закупки B={problem.budget} должен быть > 0 тыс. руб.")
    if problem.max_rack_units <= 0:
        errors.append(f"Доступная ёмкость стоек U_max={problem.max_rack_units} должна быть > 0 U.")
    if not (0.1 <= problem.max_utilization <= 1.0):
        errors.append(
            f"Коэффициент предельной загрузки eta_max={problem.max_utilization} должен быть в [0.1, 1.0]."
        )
    if problem.sla_penalty_per_unit_month < 0:
        errors.append("Штраф за нарушение SLA p_sla не может быть отрицательным.")
    if problem.risk_mode not in ("expected", "minimax", "mean"):
        errors.append(
            f"Неизвестный режим учёта неопределённости '{problem.risk_mode}'. "
            "Допустимые значения: 'expected', 'minimax', 'mean'."
        )

    if not problem.servers:
        errors.append("Список типов серверов не может быть пустым.")
    else:
        min_capex = min(s.capex for s in problem.servers)
        min_u = min(s.rack_units for s in problem.servers)
        if min_capex > problem.budget:
            errors.append(
                f"Бюджет B={problem.budget} меньше цены самого дешёвого сервера ({min_capex}); "
                "невозможно закупить ни одного сервера."
            )
        if min_u > problem.max_rack_units:
            errors.append(
                f"Ёмкость стоек U_max={problem.max_rack_units} U меньше минимального размера сервера ({min_u} U)."
            )

        for s in problem.servers:
            if s.capex <= 0:
                errors.append(f"Сервер '{s.server_id}': цена capex={s.capex} должна быть > 0.")
            if s.idle_opex_month < 0 or s.dyn_opex_month < 0:
                errors.append(f"Сервер '{s.server_id}': энергозатраты не могут быть отрицательными.")
            if s.capacity <= 0:
                errors.append(f"Сервер '{s.server_id}': производительность capacity={s.capacity} должна быть > 0.")
            if s.rack_units <= 0:
                errors.append(f"Сервер '{s.server_id}': размер rack_units={s.rack_units} должен быть >= 1 U.")
            if s.max_count < 0:
                errors.append(f"Сервер '{s.server_id}': max_count={s.max_count} не может быть отрицательным.")

    d = problem.demand
    if d.min_demand < 0:
        errors.append(f"Минимальный спрос min_demand={d.min_demand} не может быть отрицательным.")
    if d.max_demand < d.min_demand:
        errors.append(
            f"Максимальный спрос max_demand={d.max_demand} меньше минимального min_demand={d.min_demand}."
        )
    if not (d.min_demand <= d.mean <= d.max_demand):
        errors.append(
            f"Средний спрос mean={d.mean} должен находиться в интервале [{d.min_demand}, {d.max_demand}]."
        )
    if d.std < 0:
        errors.append(f"Стандартное отклонение std={d.std} не может быть отрицательным.")
    if not (0.5 <= d.worst_case_quantile < 1.0):
        errors.append(
            f"Квантиль гарантированного результата {d.worst_case_quantile} должен быть в [0.5, 1.0)."
        )
    if d.num_scenarios < 1:
        errors.append(f"Число сценариев num_scenarios={d.num_scenarios} должно быть >= 1.")

    r = problem.reserve
    if not (0.2 <= r.theta_min < r.theta_max <= 0.99):
        errors.append(
            f"Интервал порога резервирования [{r.theta_min}, {r.theta_max}] некорректен (нужно 0.2 <= min < max <= 0.99)."
        )
    if r.reserve_capacity <= 0:
        errors.append("Мощность резервного узла должна быть > 0.")

    if errors:
        raise ValidationError(errors)
