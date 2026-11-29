"""Модели данных предметной области и унифицированный интерфейс оптимизаторов."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import json


@dataclass(frozen=True)
class ServerType:
    """Описание одного типа серверов вычислительного центра."""

    server_id: str
    name: str
    capex: float            # c_i: цена закупки сервера, тыс. руб.
    idle_opex_month: float  # e_i^idle: затраты на холостой ход, тыс. руб./мес.
    dyn_opex_month: float   # e_i^dyn: динамические энергозатраты при 100% загрузке, тыс. руб./мес.
    capacity: float         # mu_i: номинальная производительность, усл. ед./с
    rack_units: int         # u_i: занимаемое место в стойке, U
    max_count: int          # n_i^max: верхняя граница числа серверов данного типа

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DemandModel:
    """Модель случайного потока запросов Lambda (усечённое нормальное распределение)."""

    mean: float             # mu_Lambda, усл. ед./с
    std: float              # sigma_Lambda, усл. ед./с
    min_demand: float       # Lambda_min, усл. ед./с
    max_demand: float       # Lambda_max, усл. ед./с
    worst_case_quantile: float = 0.99  # квантиль для принципа гарантированного результата
    num_scenarios: int = 200           # число сценариев Монте-Карло для E[F]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReserveConfig:
    """Параметры подзадачи резервирования (метод ломаных Пиявского–Шуберта)."""

    theta_min: float = 0.55       # нижняя граница порога включения резерва
    theta_max: float = 0.96       # верхняя граница порога включения резерва
    reserve_capacity: float = 360.0   # мощность резервного узла, усл. ед./с
    reserve_wake_cost: float = 420.0  # годовая стоимость частого включения/содержания резерва, тыс. руб.
    queue_penalty_weight: float = 38.0  # коэффициент нелинейного штрафа задержек SLA, тыс. руб.
    switch_spike_penalty: float = 160.0 # штраф за пиковый риск при высоком пороге, тыс. руб.

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DataCenterProblem:
    """Полная математическая постановка задачи размещения и загрузки серверов в ЦОД."""

    name: str
    horizon_months: float         # T: горизонт планирования, мес.
    budget: float                 # B: бюджет закупки, тыс. руб.
    max_rack_units: int           # U_max: доступно юнитов в стойках, U
    max_utilization: float        # eta_max: предельный рабочий коэффициент загрузки (например, 0.95)
    sla_penalty_per_unit_month: float  # p_sla: штраф за 1 усл. ед./с необслуженного спроса в мес., тыс. руб.
    risk_mode: str                # "expected" | "minimax" | "mean"
    servers: Tuple[ServerType, ...]
    demand: DemandModel
    reserve: ReserveConfig = field(default_factory=ReserveConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "horizon_months": self.horizon_months,
            "budget": self.budget,
            "max_rack_units": self.max_rack_units,
            "max_utilization": self.max_utilization,
            "sla_penalty_per_unit_month": self.sla_penalty_per_unit_month,
            "risk_mode": self.risk_mode,
            "servers": [s.to_dict() for s in self.servers],
            "demand": self.demand.to_dict(),
            "reserve": self.reserve.to_dict(),
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "DataCenterProblem":
        servers = tuple(
            ServerType(
                server_id=str(s["server_id"]),
                name=str(s["name"]),
                capex=float(s["capex"]),
                idle_opex_month=float(s["idle_opex_month"]),
                dyn_opex_month=float(s["dyn_opex_month"]),
                capacity=float(s["capacity"]),
                rack_units=int(s["rack_units"]),
                max_count=int(s["max_count"]),
            )
            for s in data["servers"]
        )
        d = data["demand"]
        demand = DemandModel(
            mean=float(d["mean"]),
            std=float(d["std"]),
            min_demand=float(d["min_demand"]),
            max_demand=float(d["max_demand"]),
            worst_case_quantile=float(d.get("worst_case_quantile", 0.99)),
            num_scenarios=int(d.get("num_scenarios", 200)),
        )
        r = data.get("reserve", {})
        reserve = ReserveConfig(
            theta_min=float(r.get("theta_min", 0.55)),
            theta_max=float(r.get("theta_max", 0.96)),
            reserve_capacity=float(r.get("reserve_capacity", 360.0)),
            reserve_wake_cost=float(r.get("reserve_wake_cost", 420.0)),
            queue_penalty_weight=float(r.get("queue_penalty_weight", 38.0)),
            switch_spike_penalty=float(r.get("switch_spike_penalty", 160.0)),
        )
        return DataCenterProblem(
            name=str(data.get("name", "Задача оптимизации ЦОД")),
            horizon_months=float(data["horizon_months"]),
            budget=float(data["budget"]),
            max_rack_units=int(data["max_rack_units"]),
            max_utilization=float(data.get("max_utilization", 0.95)),
            sla_penalty_per_unit_month=float(data["sla_penalty_per_unit_month"]),
            risk_mode=str(data.get("risk_mode", "expected")),
            servers=servers,
            demand=demand,
            reserve=reserve,
        )

    @staticmethod
    def load_json(path: str) -> "DataCenterProblem":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return DataCenterProblem.from_dict(raw)


@dataclass
class ConstraintCheck:
    """Результат проверки одного математического ограничения."""

    code: str
    description: str
    lhs: float
    relation: str
    rhs: float
    satisfied: bool
    margin: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationResult:
    """Унифицированный результат работы оптимизатора (единый интерфейс)."""

    method_name: str
    objective_value: float
    variables: Dict[str, Any]
    feasible: bool
    iterations: int
    runtime_sec: float
    constraints: List[ConstraintCheck] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method_name": self.method_name,
            "objective_value": round(float(self.objective_value), 6),
            "variables": self.variables,
            "feasible": bool(self.feasible),
            "iterations": int(self.iterations),
            "runtime_sec": round(float(self.runtime_sec), 6),
            "constraints": [c.to_dict() for c in self.constraints],
            "history": self.history,
            "metadata": self.metadata,
        }


class BaseOptimizer(ABC):
    """Абстрактный базовый класс для всех методов оптимизации системы."""

    name: str = "base"

    @abstractmethod
    def solve(self, problem: Any, params: Optional[Dict[str, Any]] = None) -> OptimizationResult:
        """Запуск алгоритма оптимизации с унифицированной сигнатурой."""
        raise NotImplementedError
