"""Собственная реализация метода ломаных Пиявского–Шуберта для 1D-оптимизации Липшицевых функций."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .models import BaseOptimizer, ConstraintCheck, OptimizationResult


@dataclass(frozen=True)
class OneDimLipschitzProblem:
    """Одномерная задача глобальной минимизации f(x) на [a, b] с константой Липшица L."""

    func: Callable[[float], float]
    a: float
    b: float
    lipschitz_const: Optional[float] = None  # если None — оценивается численно с запасом safety_factor
    safety_factor: float = 1.35
    var_name: str = "theta"


class PiyavskiiOptimizer(BaseOptimizer):
    """Метод ломаных (Пиявского–Шуберта) для гарантированного глобального минимума на [a, b]."""

    name = "piyavskii_shubert"

    def __init__(self, eps: float = 1e-3, max_iter: int = 120):
        self.eps = eps
        self.max_iter = max_iter

    @staticmethod
    def estimate_lipschitz(func: Callable[[float], float], a: float, b: float, grid_n: int = 80, safety: float = 1.35) -> float:
        xs = np.linspace(a, b, grid_n)
        ys = np.array([float(func(float(x))) for x in xs], dtype=float)
        slopes = np.abs(np.diff(ys) / np.diff(xs))
        max_slope = float(np.max(slopes)) if len(slopes) else 1.0
        return max(max_slope * safety, 1e-3)

    def solve(self, problem: OneDimLipschitzProblem, params: Optional[Dict[str, Any]] = None) -> OptimizationResult:
        t0 = time.perf_counter()
        params = params or {}
        eps = float(params.get("eps", self.eps))
        max_iter = int(params.get("max_iter", self.max_iter))

        a, b = float(problem.a), float(problem.b)
        f = problem.func
        L = (
            float(problem.lipschitz_const)
            if problem.lipschitz_const is not None
            else self.estimate_lipschitz(f, a, b, safety=problem.safety_factor)
        )

        # Начальные испытания на концах отрезка [a, b]
        pts: List[Tuple[float, float]] = [(a, float(f(a))), (b, float(f(b)))]
        pts.sort(key=lambda item: item[0])

        best_x, best_y = min(pts, key=lambda item: item[1])
        history: List[Dict[str, Any]] = []
        gap = float("inf")
        iters = 0

        if max_iter < 1 or eps <= 0:
            raise ValueError("Нужны положительные max_iter и eps")
        # После последней пробы пересчитываем оценку без дополнительного вызова f.
        for it in range(1, max_iter + 2):
            iters = min(it, max_iter)
            # Проверка локальной оценки Липшица на случай недооценки входного L
            for j in range(len(pts) - 1):
                dx = pts[j + 1][0] - pts[j][0]
                if dx > 1e-12:
                    local_slope = abs(pts[j + 1][1] - pts[j][1]) / dx
                    if local_slope > L:
                        L = local_slope * 1.2

            # Находим интервал с минимальным значением нижней ломаной (миноранты)
            best_interval_idx = 0
            min_minorant = float("inf")
            cand_x = 0.5 * (a + b)

            for j in range(len(pts) - 1):
                x1, y1 = pts[j]
                x2, y2 = pts[j + 1]
                x_star = 0.5 * (x1 + x2) - (y2 - y1) / (2.0 * L)
                x_star = min(max(x_star, x1), x2)
                m_val = 0.5 * (y1 + y2) - 0.5 * L * (x2 - x1)
                if m_val < min_minorant:
                    min_minorant = m_val
                    cand_x = x_star
                    best_interval_idx = j

            gap = best_y - min_minorant
            if it > max_iter:
                break
            history.append(
                {
                    "iter": it,
                    "x_probe": round(cand_x, 6),
                    "minorant": round(min_minorant, 6),
                    "best_x": round(best_x, 6),
                    "best_y": round(best_y, 6),
                    "gap": round(gap, 6),
                }
            )

            if gap <= eps:
                break

            y_new = float(f(cand_x))
            pts.append((cand_x, y_new))
            pts.sort(key=lambda item: item[0])
            if y_new < best_y:
                best_x, best_y = cand_x, y_new

        # Собираем вершины финальной нижней ломаной для визуализации
        sawtooth_x: List[float] = []
        sawtooth_y: List[float] = []
        for j in range(len(pts) - 1):
            x1, y1 = pts[j]
            x2, y2 = pts[j + 1]
            xm = min(max(0.5 * (x1 + x2) - (y2 - y1) / (2.0 * L), x1), x2)
            ym = 0.5 * (y1 + y2) - 0.5 * L * (x2 - x1)
            sawtooth_x.extend([x1, xm])
            sawtooth_y.extend([y1, ym])
        sawtooth_x.append(pts[-1][0])
        sawtooth_y.append(pts[-1][1])

        checks = [
            ConstraintCheck(
                code="THETA_BOUNDS",
                description=f"Порог резервирования {problem.var_name} в [{a}, {b}]",
                lhs=round(best_x, 6),
                relation="in",
                rhs=round(b, 6),
                satisfied=(a - 1e-9 <= best_x <= b + 1e-9),
                margin=round(min(best_x - a, b - best_x), 6),
            )
        ]

        dt = time.perf_counter() - t0
        return OptimizationResult(
            method_name=self.name,
            objective_value=best_y,
            variables={problem.var_name: round(best_x, 6)},
            feasible=checks[0].satisfied,
            iterations=iters,
            runtime_sec=dt,
            constraints=checks,
            history=history,
            metadata={
                "lipschitz_L": round(L, 4),
                "stop_reason": "gap" if gap <= eps else "max_iter",
                "gap_met": bool(gap <= eps),
                "eps": eps,
                "estimation_calls": 80 if problem.lipschitz_const is None else 0,
                "final_gap": round(gap, 6),
                "eval_count": len(pts),
                "sampled_points": [[round(x, 6), round(y, 6)] for x, y in pts],
                "sawtooth_x": [round(x, 6) for x in sawtooth_x],
                "sawtooth_y": [round(y, 6) for y in sawtooth_y],
            },
        )
