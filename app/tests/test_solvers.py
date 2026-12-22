"""Модульные тесты решателей (двухфазный симплекс, ГА, метод ломаных, валидация, оркестратор)."""

from __future__ import annotations

import dataclasses
import math
import os
import numpy as np
import pytest
from scipy.optimize import linprog

from src.models import DataCenterProblem
from src.orchestrator import DataCenterOptimizationSystem
from src.piyavskii import OneDimLipschitzProblem, PiyavskiiOptimizer
from src.simplex import LinearProgram, TwoPhaseSimplexOptimizer, build_load_allocation_lp
from src.validator import ValidationError, validate_problem, validate_raw_dict


DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def test_simplex_matches_scipy_small_hand_example():
    """Проверка двухфазного симплекс-метода на малом примере с ручным аналитическим решением."""
    # Серверы A (mu=100, dyn_T=48 -> 0.48/ед.) и B (mu=200, dyn_T=36 -> 0.18/ед.), n=(1, 1), спрос=250
    # Оптимум вручную: x_B = 200 (дешевле!), x_A = 50, s = 0 -> Z = 200*0.18 + 50*0.48 = 36 + 24 = 60.0
    lp = build_load_allocation_lp(
        capacities=[100.0, 200.0],
        counts=[1, 1],
        dyn_opex_horizon=[48.0, 36.0],
        max_utilization=1.0,
        sla_penalty_horizon=6.0,
        demand_value=250.0,
        server_ids=["A", "B"],
    )
    res = TwoPhaseSimplexOptimizer().solve(lp, params={"record_trace": True})
    assert res.feasible is True
    assert math.isclose(res.objective_value, 60.0, rel_tol=1e-6)
    assert math.isclose(res.variables["named"]["A"], 50.0, abs_tol=1e-6)
    assert math.isclose(res.variables["named"]["B"], 200.0, abs_tol=1e-6)
    assert math.isclose(res.variables["named"]["deficit_s"], 0.0, abs_tol=1e-6)

    assert math.isclose(300 + 450 + 12 * (3 + 2) + res.objective_value, 870.0)
    # Независимая проверка через scipy.optimize.linprog
    A_ub = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b_ub = np.array([-250.0, 100.0, 200.0])
    sp = linprog(c=lp.c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    assert math.isclose(res.objective_value, float(sp.fun), abs_tol=1e-7)


def test_simplex_handles_deficit_and_zero_server_counts():
    """Проверка симплекс-метода при нехватке мощности (нужен дефицит s > 0) и нулевых n_i."""
    lp = build_load_allocation_lp(
        capacities=[80.0, 175.0, 360.0],
        counts=[0, 2, 1],
        dyn_opex_horizon=[26.4, 45.6, 72.0],
        max_utilization=0.95,
        sla_penalty_horizon=3.36,
        demand_value=800.0,
        server_ids=["S1", "S2", "S3"],
    )
    res = TwoPhaseSimplexOptimizer().solve(lp)
    assert res.feasible is True
    # Эффективная мощность: 0 + 0.95*350 + 0.95*360 = 332.5 + 342.0 = 674.5 -> дефицит = 125.5
    assert math.isclose(res.variables["named"]["S1"], 0.0, abs_tol=1e-6)
    assert math.isclose(res.variables["named"]["deficit_s"], 125.5, abs_tol=1e-5)

    A_ub = np.vstack([-lp.A[0], lp.A[1:]])
    b_ub = np.concatenate([[-lp.b[0]], lp.b[1:]])
    sp = linprog(c=lp.c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    assert math.isclose(res.objective_value, float(sp.fun), abs_tol=1e-6)


def test_simplex_detects_infeasible_lp():
    """Проверка корректного распознавания несовместной системы ограничений в Фазе 1."""
    lp = LinearProgram(
        c=np.array([1.0, 1.0]),
        A=np.array([[1.0, 1.0], [1.0, 1.0]]),
        b=np.array([10.0, 4.0]),
        senses=(">=", "<="),
    )
    res = TwoPhaseSimplexOptimizer().solve(lp)
    assert res.feasible is False
    assert res.metadata["status"] == "infeasible"


def test_piyavskii_finds_global_minimum_of_multimodal_function():
    """Проверка метода ломаных на невыпуклой многоэкстремальной Липшицевой функции."""
    def f(x: float) -> float:
        return (x - 0.78) ** 2 * 40.0 + 0.6 * math.sin(18.0 * x)

    prob = OneDimLipschitzProblem(func=f, a=0.50, b=0.98, lipschitz_const=None, safety_factor=1.4)
    res = PiyavskiiOptimizer().solve(prob, params={"eps": 1e-3, "max_iter": 180})

    grid = np.linspace(0.50, 0.98, 5000)
    true_min = float(np.min([f(float(x)) for x in grid]))
    assert res.feasible is True
    assert abs(res.objective_value - true_min) < 2e-3


def test_validator_rejects_broken_inputs():
    """Проверка валидатора на отсутствие обязательных полей и противоречивые параметры."""
    with pytest.raises(ValidationError):
        validate_raw_dict({"budget": 1000})

    prob = DataCenterProblem.load_json(os.path.join(DATA_DIR, "example_dc.json"))
    bad_budget = dataclasses.replace(prob, budget=100.0)
    with pytest.raises(ValidationError):
        validate_problem(bad_budget)

    bad_mode = dataclasses.replace(prob, risk_mode="unknown_mode")
    with pytest.raises(ValidationError):
        validate_problem(bad_mode)


def test_full_pipeline_reproducibility_and_feasibility():
    """Проверка полной трёхэтапной системы: воспроизводимость по seed и допустимость всех ограничений."""
    prob = DataCenterProblem.load_json(os.path.join(DATA_DIR, "example_dc.json"))
    sys_opt = DataCenterOptimizationSystem()
    r1 = sys_opt.solve(prob, params={"seed": 123, "pop_size": 30, "generations": 35})
    r2 = sys_opt.solve(prob, params={"seed": 123, "pop_size": 30, "generations": 35})

    assert r1.feasible is True
    assert r1.variables["n"] == r2.variables["n"]
    assert math.isclose(r1.objective_value, r2.objective_value, rel_tol=1e-9)
    assert math.isclose(r1.variables["theta_reserve"], r2.variables["theta_reserve"], rel_tol=1e-9)


def test_minimax_requires_at_least_as_much_capacity_as_mean():
    """Проверка содержательной корректности: гарантированный результат даёт запас мощности выше среднего."""
    prob = DataCenterProblem.load_json(os.path.join(DATA_DIR, "example_dc.json"))
    sys_opt = DataCenterOptimizationSystem()
    r_mean = sys_opt.solve(dataclasses.replace(prob, risk_mode="mean"), params={"seed": 42, "pop_size": 36, "generations": 45})
    r_wc = sys_opt.solve(dataclasses.replace(prob, risk_mode="minimax"), params={"seed": 42, "pop_size": 36, "generations": 45})

    assert r_mean.feasible and r_wc.feasible
    cap_mean = r_mean.metadata["stage1_ga"]["effective_capacity"]
    cap_wc = r_wc.metadata["stage1_ga"]["effective_capacity"]
    assert cap_wc >= cap_mean


def test_gap_after_last_probe():
    problem = OneDimLipschitzProblem(func=lambda x: abs(x - .5), a=0., b=1., lipschitz_const=1.)
    res = PiyavskiiOptimizer().solve(problem, {"eps": .01, "max_iter": 1})
    assert res.metadata["final_gap"] == 0 and res.metadata["gap_met"]
    limited = PiyavskiiOptimizer().solve(dataclasses.replace(problem, lipschitz_const=2.), {"eps": .01, "max_iter": 1})
    assert limited.metadata["stop_reason"] == "max_iter"
    assert limited.metadata["final_gap"] == .25 and not limited.metadata["gap_met"]


def test_reject_unrepairable_population():
    p = DataCenterProblem.load_json(os.path.join(DATA_DIR, "example_dc.json"))
    with pytest.raises(ValidationError):
        DataCenterOptimizationSystem().solve(dataclasses.replace(p, budget=250.))
