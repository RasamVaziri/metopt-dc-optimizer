"""Собственная реализация двухфазного симплекс-метода для задач линейного программирования."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .models import BaseOptimizer, ConstraintCheck, OptimizationResult


@dataclass(frozen=True)
class LinearProgram:
    """Постановка задачи ЛП: min c^T x при ограничениях A x {<=, =, >=} b, x >= 0."""

    c: np.ndarray                 # вектор коэффициентов целевой функции (размер n)
    A: np.ndarray                 # матрица ограничений (m x n)
    b: np.ndarray                 # вектор правых частей (m,)
    senses: Tuple[str, ...]       # кортеж знаков ('<=', '=', '>=') длины m
    var_names: Optional[Tuple[str, ...]] = None


class TwoPhaseSimplexOptimizer(BaseOptimizer):
    """Двухфазный симплекс-метод с правилом Блэнда против зацикливания."""

    name = "two_phase_simplex"

    def __init__(self, tol: float = 1e-9, max_iter: int = 2000):
        self.tol = tol
        self.max_iter = max_iter

    def _pivot(self, tab: np.ndarray, row: int, col: int) -> None:
        pivot_val = tab[row, col]
        tab[row, :] /= pivot_val
        m_plus_1 = tab.shape[0]
        for r in range(m_plus_1):
            if r != row:
                factor = tab[r, col]
                if abs(factor) > 1e-15:
                    tab[r, :] -= factor * tab[row, :]

    def _run_simplex_loop(
        self,
        tab: np.ndarray,
        basis: List[int],
        max_iter: int,
        phase_label: str,
        record_trace: bool,
        trace: List[Dict[str, Any]],
    ) -> Tuple[str, int]:
        m = tab.shape[0] - 1
        n_cols = tab.shape[1] - 1
        iters = 0
        while iters < max_iter:
            rc = tab[-1, :-1]
            # Правило Блэнда: наименьший индекс столбца с отрицательной оценкой
            if m <= 10 and n_cols <= 24:
                # Для небольших таблиц не выделяем массивы индексов и отношений.
                enter_col = next((j for j, v in enumerate(rc) if v < -self.tol), -1)
                if enter_col < 0:
                    return "optimal", iters
                ratios = [(tab[i, -1] / v, i) for i, v in enumerate(tab[:m, enter_col]) if v > self.tol]
                if not ratios:
                    return "unbounded", iters
                min_ratio = min(ratios)[0]
                leave_row = min((i for value, i in ratios if value - min_ratio <= 1e-11), key=basis.__getitem__)
            else:
                neg_cols = np.where(rc < -self.tol)[0]
                if len(neg_cols) == 0:
                    return "optimal", iters
                enter_col = int(neg_cols[0])

                col_vals = tab[:m, enter_col]
                positive_rows = np.where(col_vals > self.tol)[0]
                if len(positive_rows) == 0:
                    return "unbounded", iters

                ratios = tab[positive_rows, -1] / col_vals[positive_rows]
                min_ratio = float(np.min(ratios))
                # Разрешение вырожденных ничьих по правилу Блэнда (наименьший индекс базисной переменной)
                tied = positive_rows[np.abs(ratios - min_ratio) <= 1e-11]
                leave_row = int(min(tied, key=lambda r: basis[int(r)]))

            if record_trace:
                trace.append(
                    {
                        "phase": phase_label,
                        "iter": iters + 1,
                        "enter_col": enter_col,
                        "leave_row": leave_row,
                        "leave_var": int(basis[leave_row]),
                        "min_ratio": round(min_ratio, 6),
                        "objective": round(float(-tab[-1, -1]), 6),
                    }
                )

            self._pivot(tab, leave_row, enter_col)
            basis[leave_row] = enter_col
            iters += 1

        return "max_iter", iters

    def solve(self, problem: LinearProgram, params: Optional[Dict[str, Any]] = None) -> OptimizationResult:
        t0 = time.perf_counter()
        params = params or {}
        record_trace = bool(params.get("record_trace", False))
        max_iter = int(params.get("max_iter", self.max_iter))

        c_orig = np.asarray(problem.c, dtype=float).copy()
        A_raw = np.asarray(problem.A, dtype=float).copy()
        b_raw = np.asarray(problem.b, dtype=float).copy()
        senses = list(problem.senses)
        m, n = A_raw.shape

        # Нормализация правых частей к b >= 0
        for i in range(m):
            if b_raw[i] < 0.0:
                A_raw[i, :] *= -1.0
                b_raw[i] *= -1.0
                if senses[i] == "<=":
                    senses[i] = ">="
                elif senses[i] == ">=":
                    senses[i] = "<="

        # Добавление дополнительных (slack/surplus) и искусственных переменных
        slack_cols: List[np.ndarray] = []
        art_cols: List[np.ndarray] = []
        basis: List[int] = [-1] * m

        # Сначала добавим все slack/surplus, чтобы искусственные были в самом конце таблицы
        row_slack_idx: Dict[int, int] = {}
        for i, s in enumerate(senses):
            if s == "<=":
                col = np.zeros(m, dtype=float)
                col[i] = 1.0
                row_slack_idx[i] = n + len(slack_cols)
                slack_cols.append(col)
            elif s == ">=":
                col = np.zeros(m, dtype=float)
                col[i] = -1.0
                slack_cols.append(col)

        n_non_art = n + len(slack_cols)
        art_indices: List[int] = []
        for i, s in enumerate(senses):
            if s == "<=":
                basis[i] = row_slack_idx[i]
            else:
                col = np.zeros(m, dtype=float)
                col[i] = 1.0
                art_idx = n_non_art + len(art_cols)
                art_cols.append(col)
                art_indices.append(art_idx)
                basis[i] = art_idx

        blocks = [A_raw]
        if slack_cols:
            blocks.append(np.column_stack(slack_cols))
        if art_cols:
            blocks.append(np.column_stack(art_cols))
        A_ext = np.hstack(blocks)
        total_cols = A_ext.shape[1]

        trace: List[Dict[str, Any]] = []
        total_iters = 0

        # ФАЗА 1: если есть искусственные переменные, минимизируем их сумму
        if art_indices:
            tab1 = np.zeros((m + 1, total_cols + 1), dtype=float)
            tab1[:m, :total_cols] = A_ext
            tab1[:m, -1] = b_raw
            for ai in art_indices:
                tab1[-1, ai] = 1.0
            for i in range(m):
                if basis[i] in art_indices:
                    tab1[-1, :] -= tab1[i, :]

            status1, it1 = self._run_simplex_loop(tab1, basis, max_iter, "phase1", record_trace, trace)
            total_iters += it1
            w_val = float(-tab1[-1, -1])

            if status1 != "optimal" or w_val > 1e-6:
                dt = time.perf_counter() - t0
                return OptimizationResult(
                    method_name=self.name,
                    objective_value=float("inf"),
                    variables={"x": [0.0] * n},
                    feasible=False,
                    iterations=total_iters,
                    runtime_sec=dt,
                    history=trace,
                    metadata={"status": status1 if status1 != "optimal" else "infeasible", "phase1_residual": w_val},
                )

            # Вывод вырожденных искусственных переменных из базиса
            keep_rows: List[int] = []
            for i in range(m):
                if basis[i] in art_indices:
                    pivoted = False
                    for j in range(n_non_art):
                        if abs(tab1[i, j]) > self.tol:
                            self._pivot(tab1, i, j)
                            basis[i] = j
                            pivoted = True
                            break
                    if pivoted:
                        keep_rows.append(i)
                    # Если вся строка нулевая по неискусственным переменным — ограничение линейно зависимо
                else:
                    keep_rows.append(i)

            m_eff = len(keep_rows)
            tab2 = np.zeros((m_eff + 1, n_non_art + 1), dtype=float)
            basis2: List[int] = []
            for new_r, old_r in enumerate(keep_rows):
                tab2[new_r, :n_non_art] = tab1[old_r, :n_non_art]
                tab2[new_r, -1] = tab1[old_r, -1]
                basis2.append(basis[old_r])
        else:
            m_eff = m
            tab2 = np.zeros((m_eff + 1, n_non_art + 1), dtype=float)
            tab2[:m_eff, :n_non_art] = A_ext
            tab2[:m_eff, -1] = b_raw
            basis2 = list(basis)

        # ФАЗА 2: минимизация исходной целевой функции c^T x
        c_full = np.zeros(n_non_art, dtype=float)
        c_full[:n] = c_orig
        tab2[-1, :n_non_art] = c_full
        tab2[-1, -1] = 0.0
        for i in range(m_eff):
            cb = c_full[basis2[i]]
            if abs(cb) > 1e-15:
                tab2[-1, :] -= cb * tab2[i, :]

        status2, it2 = self._run_simplex_loop(tab2, basis2, max_iter, "phase2", record_trace, trace)
        total_iters += it2

        x_full = np.zeros(n_non_art, dtype=float)
        for i, col in enumerate(basis2):
            x_full[col] = max(0.0, float(tab2[i, -1]))
        x = x_full[:n]
        obj = float(np.dot(c_orig, x))

        # Независимая проверка всех ограничений исходной задачи ЛП
        checks: List[ConstraintCheck] = []
        feasible = status2 == "optimal"
        for i in range(problem.A.shape[0]):
            lhs = float(np.dot(problem.A[i], x))
            rhs = float(problem.b[i])
            s = problem.senses[i]
            if s == "<=":
                ok = lhs <= rhs + 1e-6
                margin = rhs - lhs
            elif s == ">=":
                ok = lhs >= rhs - 1e-6
                margin = lhs - rhs
            else:
                ok = abs(lhs - rhs) <= 1e-6
                margin = -abs(lhs - rhs)
            if not ok:
                feasible = False
            checks.append(
                ConstraintCheck(
                    code=f"LP_{i + 1}",
                    description=f"Линейное ограничение #{i + 1}",
                    lhs=round(lhs, 6),
                    relation=s,
                    rhs=round(rhs, 6),
                    satisfied=ok,
                    margin=round(margin, 6),
                )
            )

        names = problem.var_names or tuple(f"x_{j + 1}" for j in range(n))
        dt = time.perf_counter() - t0
        return OptimizationResult(
            method_name=self.name,
            objective_value=obj,
            variables={"x": [round(float(v), 6) for v in x], "named": {nm: round(float(v), 6) for nm, v in zip(names, x)}},
            feasible=feasible,
            iterations=total_iters,
            runtime_sec=dt,
            constraints=checks,
            history=trace,
            metadata={"status": status2, "basis": basis2},
        )


def build_load_allocation_lp(
    capacities: Sequence[float],
    counts: Sequence[int],
    dyn_opex_horizon: Sequence[float],
    max_utilization: float,
    sla_penalty_horizon: float,
    demand_value: float,
    server_ids: Optional[Sequence[str]] = None,
) -> LinearProgram:
    """Формирует задачу ЛП распределения нагрузки x_i и дефицита s для фиксированного парка n."""
    k = len(capacities)
    # Переменные: [x_1, ..., x_k, s] (размер k + 1)
    c = np.zeros(k + 1, dtype=float)
    for i in range(k):
        c[i] = dyn_opex_horizon[i] / capacities[i]
    c[k] = sla_penalty_horizon

    # Ограничения:
    # 1) sum(x_i) + s >= demand_value
    # 2..k+1) x_i <= max_utilization * mu_i * n_i
    rows = []
    rhs = []
    senses = []

    demand_row = np.ones(k + 1, dtype=float)
    rows.append(demand_row)
    rhs.append(float(demand_value))
    senses.append(">=")

    for i in range(k):
        row = np.zeros(k + 1, dtype=float)
        row[i] = 1.0
        rows.append(row)
        rhs.append(float(max_utilization * capacities[i] * counts[i]))
        senses.append("<=")

    names = tuple(list(server_ids or [f"x_{i + 1}" for i in range(k)]) + ["deficit_s"])
    return LinearProgram(
        c=c,
        A=np.vstack(rows),
        b=np.array(rhs, dtype=float),
        senses=tuple(senses),
        var_names=names,
    )
