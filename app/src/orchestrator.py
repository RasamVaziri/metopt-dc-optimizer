"""Комплексный оркестратор трёх методов: ГА + Двухфазный симплекс + Метод ломаных Пиявского–Шуберта."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional
import numpy as np

from .demand import build_scenario_weights
from .genetic import GeneticServerOptimizer
from .models import BaseOptimizer, ConstraintCheck, DataCenterProblem, OptimizationResult
from .piyavskii import OneDimLipschitzProblem, PiyavskiiOptimizer
from .simplex import TwoPhaseSimplexOptimizer, build_load_allocation_lp
from .validator import validate_problem


def build_reserve_loss_function(
    problem: DataCenterProblem,
    main_capacity: float,
    scenarios: np.ndarray,
    weights: np.ndarray,
):
    """Формирует Липшицеву функцию g(theta) затрат и рисков порога включения резервного узла."""
    rc = problem.reserve
    T_factor = problem.horizon_months / 12.0

    def g(theta: float) -> float:
        # 1. Затраты на включение/поддержание резерва с непрерывной зоной гистерезиса шириной +/-4%
        trigger_load = theta * main_capacity
        band = max(0.04 * main_capacity, 1.0)
        wake_prob_vec = np.clip((scenarios - (trigger_load - band)) / (2.0 * band), 0.0, 1.0)
        exceed = np.maximum(0.0, scenarios - trigger_load)
        prob_wake = float(np.dot(weights, wake_prob_vec))
        avg_excess_ratio = float(np.dot(weights, exceed / max(rc.reserve_capacity, 1.0)))
        wake_cost = rc.reserve_wake_cost * T_factor * (
            0.18 + 0.55 * prob_wake + 0.45 * avg_excess_ratio + 0.25 * (1.0 - theta) ** 2
        )

        # 2. Нелинейный штраф задержки очереди (растёт при приближении порога к 1.0 по закону M/M/1)
        eff_rho = np.minimum(0.955, np.minimum(scenarios, trigger_load) / max(main_capacity, 1.0))
        queue_delay_term = float(np.dot(weights, 1.0 / (1.0 - eff_rho) - 1.0))
        queue_cost = rc.queue_penalty_weight * T_factor * queue_delay_term

        # 3. Невыпуклый компонент риска «холодного старта» при резком пике и высоком пороге
        spike_risk = rc.switch_spike_penalty * T_factor * (
            max(0.0, theta - 0.70) ** 2 * 4.8 + 0.10 * math.sin(14.0 * (theta - 0.55)) ** 2
        )
        return float(wake_cost + queue_cost + spike_risk)

    return g


class DataCenterOptimizationSystem(BaseOptimizer):
    """Единая трёхэтапная система оптимизации ЦОД (ГА + Симплекс + Метод ломаных)."""

    name = "datacenter_hybrid_3stage"

    def __init__(self) -> None:
        self.simplex = TwoPhaseSimplexOptimizer()
        self.ga = GeneticServerOptimizer(self.simplex)
        self.piyavskii = PiyavskiiOptimizer()

    def solve(self, problem: DataCenterProblem, params: Optional[Dict[str, Any]] = None) -> OptimizationResult:
        t0 = time.perf_counter()
        validate_problem(problem)
        params = params or {}
        seed = int(params.get("seed", 42))

        # Этап 1 + 2: Генетический алгоритм (внешняя задача) + Двухфазный симплекс-метод (внутренняя ЛП)
        ga_res = self.ga.solve(problem, params=params)
        best_n = ga_res.variables["n"]
        main_capacity = float(sum(s.capacity * int(ni) for s, ni in zip(problem.servers, best_n)))

        # Детальный контрольный расчёт симплекс-методом при среднем и наихудшем спросе (с трассировкой)
        T = problem.horizon_months
        dyn_T = [s.dyn_opex_month * T for s in problem.servers]
        caps = [s.capacity for s in problem.servers]
        sids = [s.server_id for s in problem.servers]
        sla_T = problem.sla_penalty_per_unit_month * T

        scenarios, weights = build_scenario_weights(problem.demand, problem.risk_mode, seed=seed)
        rep_demand = float(np.dot(scenarios, weights))
        lp_rep = build_load_allocation_lp(
            capacities=caps,
            counts=best_n,
            dyn_opex_horizon=dyn_T,
            max_utilization=problem.max_utilization,
            sla_penalty_horizon=sla_T,
            demand_value=rep_demand,
            server_ids=sids,
        )
        lp_rep_res = self.simplex.solve(lp_rep, params={"record_trace": True})

        # Этап 3: Метод ломаных Пиявского–Шуберта для подбора порога включения резерва theta*
        g_func = build_reserve_loss_function(problem, main_capacity, scenarios, weights)
        piy_problem = OneDimLipschitzProblem(
            func=g_func,
            a=problem.reserve.theta_min,
            b=problem.reserve.theta_max,
            lipschitz_const=params.get("lipschitz_L"),
            safety_factor=float(params.get("lipschitz_safety", 1.45)),
            var_name="theta",
        )
        piy_res = self.piyavskii.solve(
            piy_problem,
            params={
                "eps": float(params.get("piyavskii_eps", 0.25)),
                "max_iter": int(params.get("piyavskii_max_iter", 90)),
            },
        )

        # Сводный критерий эффективности системы = F_GA_LP(n*, x*) + g(theta*)
        total_objective = ga_res.objective_value + piy_res.objective_value
        all_checks: List[ConstraintCheck] = list(ga_res.constraints) + list(lp_rep_res.constraints) + list(piy_res.constraints)

        dt = time.perf_counter() - t0
        return OptimizationResult(
            method_name=self.name,
            objective_value=total_objective,
            variables={
                "n": best_n,
                "n_named": ga_res.variables["n_named"],
                "avg_allocation": ga_res.variables["avg_allocation"],
                "rep_demand_allocation": lp_rep_res.variables["named"],
                "expected_deficit": ga_res.variables["expected_deficit"],
                "theta_reserve": piy_res.variables["theta"],
            },
            feasible=all(c.satisfied for c in all_checks),
            iterations=ga_res.iterations + lp_rep_res.iterations + piy_res.iterations,
            runtime_sec=dt,
            constraints=all_checks,
            history=ga_res.history,
            metadata={
                "problem_name": problem.name,
                "risk_mode": problem.risk_mode,
                "seed": seed,
                "stage1_ga": {
                    "objective": round(ga_res.objective_value, 4),
                    "iterations": ga_res.iterations,
                    "runtime_sec": round(ga_res.runtime_sec, 6),
                    "cost_breakdown": ga_res.metadata["cost_breakdown"],
                    "total_nominal_capacity": ga_res.metadata["total_nominal_capacity"],
                    "effective_capacity": ga_res.metadata["effective_capacity"],
                    "unique_configs_evaluated": ga_res.metadata["unique_configs_evaluated"],
                },
                "stage2_simplex_rep": {
                    "representative_demand": round(rep_demand, 4),
                    "objective": round(lp_rep_res.objective_value, 4),
                    "iterations": lp_rep_res.iterations,
                    "runtime_sec": round(lp_rep_res.runtime_sec, 6),
                    "trace": lp_rep_res.history,
                },
                "stage3_piyavskii": {
                    "theta_opt": piy_res.variables["theta"],
                    "reserve_loss": round(piy_res.objective_value, 4),
                    "iterations": piy_res.iterations,
                    "runtime_sec": round(piy_res.runtime_sec, 6),
                    "lipschitz_L": piy_res.metadata["lipschitz_L"],
                    "gap_met": piy_res.metadata["gap_met"],
                    "stop_reason": piy_res.metadata["stop_reason"],
                    "eps": piy_res.metadata["eps"],
                    "estimation_calls": piy_res.metadata["estimation_calls"],
                    "final_gap": piy_res.metadata["final_gap"],
                    "eval_count": piy_res.metadata["eval_count"],
                    "sampled_points": piy_res.metadata["sampled_points"],
                    "sawtooth_x": piy_res.metadata["sawtooth_x"],
                    "sawtooth_y": piy_res.metadata["sawtooth_y"],
                },
            },
        )
