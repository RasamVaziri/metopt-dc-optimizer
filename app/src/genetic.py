"""Собственная реализация генетического алгоритма для выбора конфигурации серверного парка."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .validator import ValidationError
from .demand import build_scenario_weights
from .models import BaseOptimizer, ConstraintCheck, DataCenterProblem, OptimizationResult
from .simplex import TwoPhaseSimplexOptimizer, build_load_allocation_lp


class GeneticServerOptimizer(BaseOptimizer):
    """Генетический алгоритм с оператором восстановления допустимости и оценкой приспособленности через симплекс-метод."""

    name = "genetic_algorithm_with_simplex"

    def __init__(self, simplex_solver: Optional[TwoPhaseSimplexOptimizer] = None):
        self.simplex = simplex_solver or TwoPhaseSimplexOptimizer()

    def _repair(self, chrom: np.ndarray, problem: DataCenterProblem, rng: np.random.Generator) -> np.ndarray:
        """Детерминированно-стохастическое восстановление допустимости по границам, бюджету и стойкам."""
        n = chrom.astype(int).copy()
        k = len(problem.servers)
        max_counts = np.array([s.max_count for s in problem.servers], dtype=int)
        capex = np.array([s.capex for s in problem.servers], dtype=float)
        racks = np.array([s.rack_units for s in problem.servers], dtype=int)
        caps = np.array([s.capacity for s in problem.servers], dtype=float)

        n = np.clip(n, 0, max_counts)

        # 1. Снижение при превышении бюджета или места в стойках (удаляем наименее эффективный по цене/мощности)
        while float(np.dot(capex, n)) > problem.budget + 1e-9 or int(np.dot(racks, n)) > problem.max_rack_units:
            active = np.where(n > 0)[0]
            if len(active) == 0:
                break
            # Выбираем сервер для снятия с уклоном к наиболее дорогому на единицу мощности
            scores = capex[active] / caps[active]
            probs = scores / np.sum(scores)
            idx = int(rng.choice(active, p=probs))
            n[idx] -= 1

        # 2. Гарантия ненулевого парка и минимальной мощности >= Lambda_min (если бюджет позволяет)
        min_req = problem.demand.min_demand
        while float(np.dot(caps, n)) * problem.max_utilization < min_req - 1e-9:
            # Найти серверы, которые ещё помещаются в бюджет, стойки и max_count
            candidates = [
                i
                for i in range(k)
                if n[i] < max_counts[i]
                and float(np.dot(capex, n)) + capex[i] <= problem.budget + 1e-9
                and int(np.dot(racks, n)) + racks[i] <= problem.max_rack_units
            ]
            if not candidates:
                break
            best_i = max(candidates, key=lambda i: caps[i] / capex[i])
            n[best_i] += 1

        return n

    def evaluate_configuration(
        self,
        counts: np.ndarray,
        problem: DataCenterProblem,
        scenarios: np.ndarray,
        weights: np.ndarray,
        cache: Optional[Dict[Tuple[int, ...], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Оценивает полные затраты (CAPEX + Idle OPEX + LP Dyn OPEX + SLA Penalty) для вектора n."""
        key = tuple(int(v) for v in counts)
        if cache is not None and key in cache:
            return cache[key]

        T = problem.horizon_months
        capex_arr = np.array([s.capex for s in problem.servers], dtype=float)
        idle_arr = np.array([s.idle_opex_month * T for s in problem.servers], dtype=float)
        dyn_arr = np.array([s.dyn_opex_month * T for s in problem.servers], dtype=float)
        cap_arr = np.array([s.capacity for s in problem.servers], dtype=float)
        server_ids = [s.server_id for s in problem.servers]

        fixed_capex = float(np.dot(capex_arr, counts))
        fixed_idle = float(np.dot(idle_arr, counts))
        sla_pen_T = problem.sla_penalty_per_unit_month * T

        # Чтобы ускорить оценку при 200 сценариях, используем квантильное кэширование или решаем ЛП на каждом сценарии.
        # Для 4 типов серверов и 15..25 репрезентативных страт симплекс работает за миллисекунды!
        expected_lp_cost = 0.0
        expected_dyn = 0.0
        expected_sla = 0.0
        expected_deficit = 0.0
        avg_alloc = np.zeros(len(counts), dtype=float)
        simplex_iters_total = 0

        for lam, w in zip(scenarios, weights):
            lp = build_load_allocation_lp(
                capacities=cap_arr,
                counts=counts,
                dyn_opex_horizon=dyn_arr,
                max_utilization=problem.max_utilization,
                sla_penalty_horizon=sla_pen_T,
                demand_value=float(lam),
                server_ids=server_ids,
            )
            res = self.simplex.solve(lp)
            if not res.feasible:
                raise ValidationError(["Не удалось решить задачу распределения нагрузки"])
            simplex_iters_total += res.iterations
            x_vec = np.array(res.variables["x"], dtype=float)
            x_alloc = x_vec[:-1]
            deficit = float(x_vec[-1])
            dyn_cost = float(np.dot(dyn_arr / cap_arr, x_alloc))
            sla_cost = sla_pen_T * deficit

            expected_lp_cost += float(w) * res.objective_value
            expected_dyn += float(w) * dyn_cost
            expected_sla += float(w) * sla_cost
            expected_deficit += float(w) * deficit
            avg_alloc += float(w) * x_alloc

        total_cost = fixed_capex + fixed_idle + expected_lp_cost
        out = {
            "total_cost": total_cost,
            "capex": fixed_capex,
            "idle_opex": fixed_idle,
            "dyn_opex": expected_dyn,
            "sla_penalty": expected_sla,
            "expected_deficit": expected_deficit,
            "avg_allocation": avg_alloc.tolist(),
            "simplex_iters": simplex_iters_total,
        }
        if cache is not None:
            cache[key] = out
        return out

    def solve(self, problem: DataCenterProblem, params: Optional[Dict[str, Any]] = None) -> OptimizationResult:
        t0 = time.perf_counter()
        params = params or {}
        pop_size = int(params.get("pop_size", 40))
        generations = int(params.get("generations", 60))
        crossover_rate = float(params.get("crossover_rate", 0.85))
        mutation_rate = float(params.get("mutation_rate", 0.25))
        tournament_k = int(params.get("tournament_k", 3))
        elitism = int(params.get("elitism", 2))
        stagnation_limit = int(params.get("stagnation_limit", 20))
        seed = int(params.get("seed", 42))
        eval_scenarios_cap = int(params.get("ga_scenario_strata", 25))

        rng = np.random.default_rng(seed)
        k = len(problem.servers)
        max_counts = np.array([s.max_count for s in problem.servers], dtype=int)

        if pop_size < max(tournament_k, 3) or generations < 1:
            raise ValidationError(["Размер популяции должен быть не меньше размера турнира и 3, число поколений — не меньше 1."])
        def fitness(ind):
            if problem.max_utilization * sum(s.capacity * int(v) for s, v in zip(problem.servers, ind)) < problem.demand.min_demand - 1e-9:
                return {"total_cost": float("inf")}
            return self.evaluate_configuration(ind, problem, ga_scenarios, ga_weights, cache)

        # Полная выборка сценариев (для финальной точной оценки) и стратифицированная выборка (для быстрой эволюции)
        full_scenarios, full_weights = build_scenario_weights(problem.demand, problem.risk_mode, seed=seed)
        if len(full_scenarios) > eval_scenarios_cap:
            sorted_sc = np.sort(full_scenarios)
            bins = np.array_split(sorted_sc, eval_scenarios_cap)
            ga_scenarios = np.array([float(np.mean(b)) for b in bins], dtype=float)
            ga_weights = np.array([len(b) / len(full_scenarios) for b in bins], dtype=float)
        else:
            ga_scenarios, ga_weights = full_scenarios, full_weights

        cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}

        # Инициализация популяции с разнообразием и гарантированной допустимостью
        population: List[np.ndarray] = []
        for idx in range(pop_size):
            if idx < k:
                # Однородные затравки (упор на тип idx) для широкого охвата вершин
                vec = np.zeros(k, dtype=int)
                vec[idx] = max_counts[idx]
            else:
                vec = rng.integers(0, max_counts + 1)
            population.append(self._repair(vec, problem, rng))

        history: List[Dict[str, Any]] = []
        best_chrom = population[0].copy()
        best_eval = fitness(best_chrom)
        no_improve = 0
        gens_run = 0

        for gen in range(1, generations + 1):
            gens_run = gen
            evals = [fitness(ind) for ind in population]
            costs = np.array([e["total_cost"] for e in evals], dtype=float)

            valid = np.isfinite(costs)
            if not valid.any():
                raise ValidationError(["ГА не нашёл допустимого парка. Проверьте бюджет, квоты и минимальную мощность."])
            order = np.argsort(costs)
            gen_best_idx = int(order[0])
            gen_best_cost = float(costs[gen_best_idx])

            if gen_best_cost < best_eval["total_cost"] - 1e-6:
                best_chrom = population[gen_best_idx].copy()
                best_eval = evals[gen_best_idx]
                no_improve = 0
            else:
                no_improve += 1

            history.append(
                {
                    "generation": gen,
                    "best_cost": round(best_eval["total_cost"], 4),
                    "gen_best_cost": round(gen_best_cost, 4),
                    "mean_cost": round(float(np.mean(costs[valid])), 4),
                    "best_n": [int(v) for v in best_chrom],
                }
            )

            if no_improve >= stagnation_limit:
                break

            # Формирование следующего поколения
            next_pop: List[np.ndarray] = [population[int(order[e])].copy() for e in range(min(elitism, pop_size))]

            while len(next_pop) < pop_size:
                # Турнирная селекция
                p1_idx = int(min(rng.choice(pop_size, size=tournament_k, replace=False), key=lambda i: costs[i]))
                p2_idx = int(min(rng.choice(pop_size, size=tournament_k, replace=False), key=lambda i: costs[i]))
                parent1, parent2 = population[p1_idx], population[p2_idx]

                # Равномерный кроссовер
                if rng.random() < crossover_rate:
                    mask = rng.random(k) < 0.5
                    child = np.where(mask, parent1, parent2).copy()
                else:
                    child = parent1.copy()

                # Целочисленная мутация +/- 1..2
                for j in range(k):
                    if rng.random() < mutation_rate:
                        delta = int(rng.choice([-2, -1, 1, 2]))
                        child[j] = int(np.clip(child[j] + delta, 0, max_counts[j]))

                child = self._repair(child, problem, rng)
                next_pop.append(child)

            population = next_pop

        # Финальная точная оценка лучшей особи на ПОЛНОМ наборе сценариев (200 Монте-Карло или minimax)
        final_eval = self.evaluate_configuration(best_chrom, problem, full_scenarios, full_weights)

        capex_sum = float(sum(s.capex * int(n_i) for s, n_i in zip(problem.servers, best_chrom)))
        rack_sum = int(sum(s.rack_units * int(n_i) for s, n_i in zip(problem.servers, best_chrom)))
        eff_cap = float(sum(s.capacity * int(n_i) for s, n_i in zip(problem.servers, best_chrom))) * problem.max_utilization

        checks = [
            ConstraintCheck(
                code="C1_BUDGET",
                description="Ограничение бюджета закупки sum(c_i * n_i) <= B",
                lhs=round(capex_sum, 4),
                relation="<=",
                rhs=round(problem.budget, 4),
                satisfied=capex_sum <= problem.budget + 1e-6,
                margin=round(problem.budget - capex_sum, 4),
            ),
            ConstraintCheck(
                code="C2_RACKS",
                description="Ограничение ёмкости стоек sum(u_i * n_i) <= U_max",
                lhs=float(rack_sum),
                relation="<=",
                rhs=float(problem.max_rack_units),
                satisfied=rack_sum <= problem.max_rack_units,
                margin=float(problem.max_rack_units - rack_sum),
            ),
            ConstraintCheck(
                code="C3_MIN_CAP",
                description="Минимальная эффективная мощность парка >= Lambda_min",
                lhs=round(eff_cap, 4),
                relation=">=",
                rhs=round(problem.demand.min_demand, 4),
                satisfied=eff_cap >= problem.demand.min_demand - 1e-6,
                margin=round(eff_cap - problem.demand.min_demand, 4),
            ),
        ]
        for s, n_i in zip(problem.servers, best_chrom):
            checks.append(
                ConstraintCheck(
                    code=f"C6_BOUND_{s.server_id}",
                    description=f"Границы закупки 0 <= n({s.server_id}) <= {s.max_count}",
                    lhs=float(int(n_i)),
                    relation="<=",
                    rhs=float(s.max_count),
                    satisfied=(0 <= int(n_i) <= s.max_count),
                    margin=float(s.max_count - int(n_i)),
                )
            )

        dt = time.perf_counter() - t0
        return OptimizationResult(
            method_name=self.name,
            objective_value=final_eval["total_cost"],
            variables={
                "n": [int(v) for v in best_chrom],
                "n_named": {s.server_id: int(v) for s, v in zip(problem.servers, best_chrom)},
                "avg_allocation": {
                    s.server_id: round(float(val), 4)
                    for s, val in zip(problem.servers, final_eval["avg_allocation"])
                },
                "expected_deficit": round(float(final_eval["expected_deficit"]), 4),
            },
            feasible=all(c.satisfied for c in checks),
            iterations=gens_run,
            runtime_sec=dt,
            constraints=checks,
            history=history,
            metadata={
                "seed": seed,
                "risk_mode": problem.risk_mode,
                "unique_configs_evaluated": len(cache),
                "total_nominal_capacity": round(float(sum(s.capacity * int(n_i) for s, n_i in zip(problem.servers, best_chrom))), 4),
                "effective_capacity": round(eff_cap, 4),
                "cost_breakdown": {
                    "capex": round(final_eval["capex"], 4),
                    "idle_opex": round(final_eval["idle_opex"], 4),
                    "dyn_opex": round(final_eval["dyn_opex"], 4),
                    "sla_penalty": round(final_eval["sla_penalty"], 4),
                    "total": round(final_eval["total_cost"], 4),
                },
            },
        )
