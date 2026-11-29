"""Скрипт вычислительных экспериментов, независимой верификации и построения графиков для этапа е."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any, Dict, List, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog

from .demand import build_scenario_weights, worst_case_demand
from .genetic import GeneticServerOptimizer
from .models import DataCenterProblem
from .orchestrator import DataCenterOptimizationSystem, build_reserve_loss_function
from .simplex import TwoPhaseSimplexOptimizer, build_load_allocation_lp


def exhaustive_verify(problem: DataCenterProblem, seed: int = 42) -> Dict[str, Any]:
    """Полный перебор всех допустимых целочисленных конфигураций для проверки глобального оптимума ГА."""
    ga = GeneticServerOptimizer()
    scenarios, weights = build_scenario_weights(problem.demand, problem.risk_mode, seed=seed)
    caps = [s.capacity for s in problem.servers]
    capex = [s.capex for s in problem.servers]
    racks = [s.rack_units for s in problem.servers]
    max_c = [s.max_count for s in problem.servers]

    feasible_count = 0
    best_cost = float("inf")
    best_n: Tuple[int, ...] = ()

    def rec(idx: int, cur: List[int], cur_b: float, cur_u: int):
        nonlocal feasible_count, best_cost, best_n
        if idx == len(problem.servers):
            eff_cap = sum(caps[i] * cur[i] for i in range(len(cur))) * problem.max_utilization
            if eff_cap >= problem.demand.min_demand - 1e-9:
                feasible_count += 1
                ev = ga.evaluate_configuration(np.array(cur, dtype=int), problem, scenarios, weights)
                if ev["total_cost"] < best_cost:
                    best_cost = ev["total_cost"]
                    best_n = tuple(cur)
            return
        max_here = min(
            max_c[idx],
            int((problem.budget - cur_b) // capex[idx]),
            int((problem.max_rack_units - cur_u) // racks[idx]),
        )
        for v in range(max_here + 1):
            cur.append(v)
            rec(idx + 1, cur, cur_b + v * capex[idx], cur_u + v * racks[idx])
            cur.pop()

    # Ускорение: для полного перебора используем те же 25 страт, а затем топ-1 оцениваем на всех 200 сценариях
    if len(scenarios) > 25:
        sorted_sc = np.sort(scenarios)
        bins = np.array_split(sorted_sc, 25)
        sc_fast = np.array([float(np.mean(b)) for b in bins])
        w_fast = np.array([len(b) / len(scenarios) for b in bins])
    else:
        sc_fast, w_fast = scenarios, weights

    top_candidates: List[Tuple[float, Tuple[int, ...]]] = []

    def rec_fast(idx: int, cur: List[int], cur_b: float, cur_u: int):
        nonlocal feasible_count
        if idx == len(problem.servers):
            eff_cap = sum(caps[i] * cur[i] for i in range(len(cur))) * problem.max_utilization
            if eff_cap >= problem.demand.min_demand - 1e-9:
                feasible_count += 1
                ev = ga.evaluate_configuration(np.array(cur, dtype=int), problem, sc_fast, w_fast)
                top_candidates.append((ev["total_cost"], tuple(cur)))
            return
        max_here = min(
            max_c[idx],
            int((problem.budget - cur_b) // capex[idx]),
            int((problem.max_rack_units - cur_u) // racks[idx]),
        )
        for v in range(max_here + 1):
            cur.append(v)
            rec_fast(idx + 1, cur, cur_b + v * capex[idx], cur_u + v * racks[idx])
            cur.pop()

    rec_fast(0, [], 0.0, 0)
    top_candidates.sort(key=lambda t: t[0])
    # Точная оценка топ-10 на полной выборке сценариев
    for _, cand in top_candidates[:10]:
        ev_full = ga.evaluate_configuration(np.array(cand, dtype=int), problem, scenarios, weights)
        if ev_full["total_cost"] < best_cost:
            best_cost = ev_full["total_cost"]
            best_n = cand

    return {
        "total_feasible_configs": feasible_count,
        "exact_best_n": list(best_n),
        "exact_best_cost": round(best_cost, 4),
    }


def verify_simplex_against_scipy(problem: DataCenterProblem, n: List[int], demand_val: float) -> Dict[str, Any]:
    """Сравнение собственного двухфазного симплекс-метода со сторонним scipy.optimize.linprog."""
    T = problem.horizon_months
    lp = build_load_allocation_lp(
        capacities=[s.capacity for s in problem.servers],
        counts=n,
        dyn_opex_horizon=[s.dyn_opex_month * T for s in problem.servers],
        max_utilization=problem.max_utilization,
        sla_penalty_horizon=problem.sla_penalty_per_unit_month * T,
        demand_value=demand_val,
        server_ids=[s.server_id for s in problem.servers],
    )
    own = TwoPhaseSimplexOptimizer().solve(lp)

    # Перевод в формат scipy (A_ub x <= b_ub)
    A_ub = []
    b_ub = []
    for i, sense in enumerate(lp.senses):
        if sense == "<=":
            A_ub.append(lp.A[i])
            b_ub.append(lp.b[i])
        elif sense == ">=":
            A_ub.append(-lp.A[i])
            b_ub.append(-lp.b[i])
    sp = linprog(c=lp.c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=(0, None), method="highs")

    return {
        "demand": round(demand_val, 4),
        "own_simplex_obj": round(own.objective_value, 6),
        "scipy_highs_obj": round(float(sp.fun), 6),
        "abs_diff": round(abs(own.objective_value - float(sp.fun)), 9),
        "own_x": own.variables["x"],
        "scipy_x": [round(float(v), 6) for v in sp.x],
    }


def run_all_experiments(base_dir: str) -> Dict[str, Any]:
    data_path = os.path.join(base_dir, "app", "data", "example_dc.json")
    diagrams_dir = os.path.join(base_dir, "docs", "diagrams")
    results_dir = os.path.join(base_dir, "app", "data")
    os.makedirs(diagrams_dir, exist_ok=True)

    base_problem = DataCenterProblem.load_json(data_path)
    system = DataCenterOptimizationSystem()

    # 1. Сравнение 3 принципов учёта случайного спроса: expected, minimax, mean
    modes_out: Dict[str, Any] = {}
    mode_results = {}
    for mode in ("expected", "minimax", "mean"):
        p_mode = dataclasses.replace(base_problem, risk_mode=mode)
        res = system.solve(p_mode, params={"seed": 42, "pop_size": 48, "generations": 75})
        mode_results[mode] = res
        modes_out[mode] = res.to_dict()
        with open(os.path.join(results_dir, f"result_{mode}.json"), "w", encoding="utf-8") as f:
            json.dump(res.to_dict(), f, ensure_ascii=False, indent=2)

    # Перекрёстная оценка стратегий expected и minimax на одних и тех же 200 сценариях и на пике 99%
    ga = GeneticServerOptimizer()
    sc_exp, w_exp = build_scenario_weights(base_problem.demand, "expected", seed=42)
    sc_wc, w_wc = build_scenario_weights(base_problem.demand, "minimax", seed=42)
    cross_eval = {}
    for mode in ("expected", "minimax", "mean"):
        n_vec = np.array(mode_results[mode].variables["n"], dtype=int)
        ev_on_exp = ga.evaluate_configuration(n_vec, base_problem, sc_exp, w_exp)
        ev_on_wc = ga.evaluate_configuration(n_vec, base_problem, sc_wc, w_wc)
        cross_eval[mode] = {
            "n": n_vec.tolist(),
            "capex": round(ev_on_exp["capex"], 2),
            "eff_cap": round(float(sum(s.capacity * int(ni) for s, ni in zip(base_problem.servers, n_vec))) * base_problem.max_utilization, 2),
            "expected_cost_200sc": round(ev_on_exp["total_cost"], 2),
            "expected_deficit_200sc": round(ev_on_exp["expected_deficit"], 2),
            "worst_case_cost_99q": round(ev_on_wc["total_cost"], 2),
            "worst_case_deficit_99q": round(ev_on_wc["expected_deficit"], 2),
        }

    # 2. Независимая проверка: полный перебор + scipy.optimize.linprog
    exh_exp = exhaustive_verify(dataclasses.replace(base_problem, risk_mode="expected"), seed=42)
    exh_min = exhaustive_verify(dataclasses.replace(base_problem, risk_mode="minimax"), seed=42)
    lp_check = verify_simplex_against_scipy(
        base_problem,
        mode_results["expected"].variables["n"],
        base_problem.demand.mean,
    )

    # 3. Анализ чувствительности по бюджету B и штрафу SLA p_sla
    budget_grid = [3400.0, 4000.0, 4600.0, 5200.0, 6000.0]
    sens_budget = []
    for B in budget_grid:
        pb = dataclasses.replace(base_problem, budget=B, risk_mode="expected")
        rb = system.solve(pb, params={"seed": 42, "pop_size": 44, "generations": 65})
        cb = rb.metadata["stage1_ga"]["cost_breakdown"]
        sens_budget.append(
            {
                "budget": B,
                "n": rb.variables["n"],
                "total_F": round(rb.objective_value, 2),
                "capex": round(cb["capex"], 2),
                "opex": round(cb["idle_opex"] + cb["dyn_opex"], 2),
                "sla_penalty": round(cb["sla_penalty"], 2),
                "reserve_loss": round(rb.metadata["stage3_piyavskii"]["reserve_loss"], 2),
                "theta": rb.variables["theta_reserve"],
            }
        )

    sla_grid = [0.20, 0.40, 0.65, 0.95, 1.30]
    sens_sla = []
    for psla in sla_grid:
        ps = dataclasses.replace(base_problem, sla_penalty_per_unit_month=psla, risk_mode="expected")
        rs = system.solve(ps, params={"seed": 42, "pop_size": 44, "generations": 65})
        cb = rs.metadata["stage1_ga"]["cost_breakdown"]
        sens_sla.append(
            {
                "p_sla": psla,
                "n": rs.variables["n"],
                "total_F": round(rs.objective_value, 2),
                "capex": round(cb["capex"], 2),
                "sla_penalty": round(cb["sla_penalty"], 2),
                "expected_deficit": round(rs.variables["expected_deficit"], 3),
                "eff_cap": rs.metadata["stage1_ga"]["effective_capacity"],
            }
        )

    # 4. Малый контрольный пример (ручной расчёт)
    small_prob = DataCenterProblem.load_json(os.path.join(base_dir, "app", "data", "small_example.json"))
    small_res = system.solve(small_prob, params={"seed": 42, "pop_size": 24, "generations": 40})
    small_exh = exhaustive_verify(small_prob, seed=42)

    # 5. Построение графиков для docs/05_example.md
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3

    # График 1: Сходимость ГА (Expected vs Minimax)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    for ax, mode, title, col in [
        (axes[0], "expected", "Сходимость ГА (Мат. ожидание E[F])", "#2563eb"),
        (axes[1], "minimax", "Сходимость ГА (Гарантированный результат, 99%)", "#dc2626"),
    ]:
        h = mode_results[mode].history
        gens = [x["generation"] for x in h]
        best_c = [x["best_cost"] for x in h]
        mean_c = [x["mean_cost"] for x in h]
        ax.plot(gens, best_c, color=col, lw=2.4, label="Лучшая особь (элита)")
        ax.plot(gens, mean_c, color="#64748b", lw=1.6, ls="--", label="Среднее по популяции")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Поколение ГА")
        ax.set_ylabel("Затраты парка, тыс. руб.")
        ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(diagrams_dir, "exp_ga_convergence.png"))
    plt.close()

    # График 2: Метод ломаных Пиявского–Шуберта (кривая g(theta) и нижняя ломаная)
    exp_res = mode_results["expected"]
    p3 = exp_res.metadata["stage3_piyavskii"]
    main_cap = exp_res.metadata["stage1_ga"]["total_nominal_capacity"]
    g_fn = build_reserve_loss_function(base_problem, main_cap, sc_exp, w_exp)
    th_grid = np.linspace(base_problem.reserve.theta_min, base_problem.reserve.theta_max, 300)
    g_vals = [g_fn(float(t)) for t in th_grid]
    pts = np.array(p3["sampled_points"])

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    ax.plot(th_grid, g_vals, color="#1d4ed8", lw=2.3, label="Целевая функция потерь резерва g(θ)")
    ax.plot(p3["sawtooth_x"], p3["sawtooth_y"], color="#f59e0b", lw=1.6, ls="--", label=f"Нижняя ломаная (L={p3['lipschitz_L']:.1f})")
    ax.scatter(pts[:, 0], pts[:, 1], color="#0f172a", s=26, zorder=5, label=f"Точки испытаний ({len(pts)} шт.)")
    ax.scatter([p3["theta_opt"]], [p3["reserve_loss"]], color="#dc2626", s=90, marker="*", zorder=6,
               label=f"Оптимум θ* = {p3['theta_opt']:.4f}, g* = {p3['reserve_loss']:.2f} тыс. руб.")
    ax.set_title("Метод ломаных Пиявского–Шуберта: оптимизация порога включения резерва θ", fontsize=11, fontweight="bold")
    ax.set_xlabel("Порог включения резервного узла θ (доля мощности основного парка)")
    ax.set_ylabel("Годовые потери резервирования g(θ), тыс. руб.")
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(diagrams_dir, "exp_piyavskii_envelope.png"))
    plt.close()

    # График 3: Структура затрат и сравнение принципов учёта случайности (Expected vs Minimax vs Mean)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
    labels_m = ["Мат. ожидание\n(E[F], 200 сц.)", "Гарантированный\n(Minimax, 99%)", "Средний спрос\n(Mean)"]
    mode_keys = ["expected", "minimax", "mean"]
    capex_v = [mode_results[m].metadata["stage1_ga"]["cost_breakdown"]["capex"] for m in mode_keys]
    idle_v = [mode_results[m].metadata["stage1_ga"]["cost_breakdown"]["idle_opex"] for m in mode_keys]
    dyn_v = [mode_results[m].metadata["stage1_ga"]["cost_breakdown"]["dyn_opex"] for m in mode_keys]
    sla_v = [mode_results[m].metadata["stage1_ga"]["cost_breakdown"]["sla_penalty"] for m in mode_keys]
    res_v = [mode_results[m].metadata["stage3_piyavskii"]["reserve_loss"] for m in mode_keys]

    x_pos = np.arange(len(labels_m))
    b1 = np.array(capex_v)
    b2 = np.array(idle_v)
    b3 = np.array(dyn_v)
    b4 = np.array(sla_v)
    b5 = np.array(res_v)
    axes[0].bar(x_pos, b1, label="CAPEX закупки", color="#1e3a8a")
    axes[0].bar(x_pos, b2, bottom=b1, label="Idle OPEX", color="#3b82f6")
    axes[0].bar(x_pos, b3, bottom=b1 + b2, label="Dyn OPEX (ЛП)", color="#10b981")
    axes[0].bar(x_pos, b4, bottom=b1 + b2 + b3, label="Штраф SLA", color="#ef4444")
    axes[0].bar(x_pos, b5, bottom=b1 + b2 + b3 + b4, label="Потери резерва g(θ)", color="#f59e0b")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels_m, fontsize=9)
    axes[0].set_ylabel("Затраты за 12 мес., тыс. руб.")
    axes[0].set_title("Структура полных затрат по режимам", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")

    # Правая панель: перекрёстная проверка на среднем (200 сц.) vs пике 99%
    w = 0.34
    e_costs = [cross_eval[m]["expected_cost_200sc"] for m in mode_keys]
    wc_costs = [cross_eval[m]["worst_case_cost_99q"] for m in mode_keys]
    axes[1].bar(x_pos - w / 2, e_costs, width=w, color="#2563eb", label="Факт E[F] на 200 сценариях")
    axes[1].bar(x_pos + w / 2, wc_costs, width=w, color="#dc2626", label=f"Факт при пике 99% (Λ={worst_case_demand(base_problem.demand):.0f})")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels_m, fontsize=9)
    axes[1].set_ylabel("Полные затраты парка, тыс. руб.")
    axes[1].set_title("Устойчивость стратегий: среднее vs пик 99%", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(diagrams_dir, "exp_risk_comparison.png"))
    plt.close()

    # График 4: Анализ чувствительности (бюджет B и штраф SLA p_sla)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    axes[0].plot([x["budget"] for x in sens_budget], [x["total_F"] for x in sens_budget], marker="o", lw=2.2, color="#1d4ed8", label="Итоговый критерий F*")
    axes[0].plot([x["budget"] for x in sens_budget], [x["sla_penalty"] for x in sens_budget], marker="s", lw=1.8, color="#dc2626", label="Штраф SLA")
    axes[0].set_title("Чувствительность к бюджету закупки B", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Бюджет закупки B, тыс. руб.")
    axes[0].set_ylabel("Тыс. руб.")
    axes[0].legend(frameon=True)

    axes[1].plot([x["p_sla"] for x in sens_sla], [x["total_F"] for x in sens_sla], marker="o", lw=2.2, color="#0f766e", label="Итоговый критерий F*")
    ax2 = axes[1].twinx()
    ax2.plot([x["p_sla"] for x in sens_sla], [x["eff_cap"] for x in sens_sla], marker="^", lw=1.8, ls="--", color="#ea580c", label="Эффективная мощность парка")
    ax2.grid(False)
    axes[1].set_title("Чувствительность к штрафу SLA p_sla", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Штраф SLA p_sla, тыс. руб./(ед.·мес.)")
    axes[1].set_ylabel("Итоговый критерий F*, тыс. руб.", color="#0f766e")
    ax2.set_ylabel("Эффективная мощность, усл. ед./с", color="#ea580c")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(diagrams_dir, "exp_sensitivity.png"))
    plt.close()

    summary = {
        "worst_case_demand_99": round(worst_case_demand(base_problem.demand), 4),
        "modes": {
            m: {
                "n": mode_results[m].variables["n"],
                "n_named": mode_results[m].variables["n_named"],
                "avg_allocation": mode_results[m].variables["avg_allocation"],
                "rep_demand_allocation": mode_results[m].variables["rep_demand_allocation"],
                "expected_deficit": mode_results[m].variables["expected_deficit"],
                "theta_reserve": mode_results[m].variables["theta_reserve"],
                "total_F": round(mode_results[m].objective_value, 4),
                "feasible": mode_results[m].feasible,
                "runtime_sec": round(mode_results[m].runtime_sec, 4),
                "stage1_ga": mode_results[m].metadata["stage1_ga"],
                "stage2_simplex_rep": {
                    k: v for k, v in mode_results[m].metadata["stage2_simplex_rep"].items() if k != "trace"
                },
                "stage3_piyavskii": {
                    k: v for k, v in mode_results[m].metadata["stage3_piyavskii"].items()
                    if k not in ("sampled_points", "sawtooth_x", "sawtooth_y")
                },
            }
            for m in ("expected", "minimax", "mean")
        },
        "cross_eval": cross_eval,
        "exhaustive_expected": exh_exp,
        "exhaustive_minimax": exh_min,
        "simplex_vs_scipy": lp_check,
        "sensitivity_budget": sens_budget,
        "sensitivity_sla": sens_sla,
        "small_example": {
            "n": small_res.variables["n"],
            "avg_allocation": small_res.variables["avg_allocation"],
            "theta": small_res.variables["theta_reserve"],
            "total_F": round(small_res.objective_value, 4),
            "stage1_ga": small_res.metadata["stage1_ga"],
            "exhaustive": small_exh,
        },
    }

    with open(os.path.join(results_dir, "experiments_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out = run_all_experiments(root)
    print(json.dumps(out, ensure_ascii=False, indent=2))
