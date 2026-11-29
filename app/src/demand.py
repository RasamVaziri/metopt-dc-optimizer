"""Генерация сценариев случайного спроса Lambda (усечённое нормальное распределение)."""

from __future__ import annotations

import math
from typing import List, Tuple
import numpy as np
from .models import DemandModel


def _norm_ppf(p: float) -> float:
    """Аппроксимация обратной функции стандартного нормального распределения (Acklam)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Вероятность p={p} должна быть в (0, 1).")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    )


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def worst_case_demand(demand: DemandModel) -> float:
    """Квантиль уровня worst_case_quantile для усечённого нормального распределения Lambda."""
    if demand.std <= 1e-12:
        return float(demand.mean)
    alpha = (demand.min_demand - demand.mean) / demand.std
    beta = (demand.max_demand - demand.mean) / demand.std
    cdf_a = _norm_cdf(alpha)
    cdf_b = _norm_cdf(beta)
    p_eff = cdf_a + demand.worst_case_quantile * (cdf_b - cdf_a)
    p_eff = min(max(p_eff, 1e-12), 1.0 - 1e-12)
    z = _norm_ppf(p_eff)
    val = demand.mean + demand.std * z
    return float(min(max(val, demand.min_demand), demand.max_demand))


def sample_demand_scenarios(demand: DemandModel, seed: int = 42) -> np.ndarray:
    """Воспроизводимая выборка сценариев усечённого нормального спроса (стратифицированный LHS)."""
    if demand.std <= 1e-12 or demand.num_scenarios == 1:
        return np.full(demand.num_scenarios, float(demand.mean), dtype=float)

    rng = np.random.default_rng(seed)
    m = demand.num_scenarios
    alpha = (demand.min_demand - demand.mean) / demand.std
    beta = (demand.max_demand - demand.mean) / demand.std
    cdf_a = _norm_cdf(alpha)
    cdf_b = _norm_cdf(beta)

    # Стратифицированная выборка по квантилям даёт низкую дисперсию оценки E[F]
    u = (np.arange(m) + rng.uniform(0.0, 1.0, size=m)) / m
    rng.shuffle(u)
    p = cdf_a + u * (cdf_b - cdf_a)
    samples = np.array(
        [demand.mean + demand.std * _norm_ppf(float(min(max(pi, 1e-12), 1.0 - 1e-12))) for pi in p],
        dtype=float,
    )
    return np.clip(samples, demand.min_demand, demand.max_demand)


def build_scenario_weights(demand: DemandModel, risk_mode: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Возвращает (значения спроса, веса сценариев) для заданного принципа учёта случайности."""
    if risk_mode == "minimax":
        wc = worst_case_demand(demand)
        return np.array([wc], dtype=float), np.array([1.0], dtype=float)
    if risk_mode == "mean":
        return np.array([float(demand.mean)], dtype=float), np.array([1.0], dtype=float)
    if risk_mode == "expected":
        samples = sample_demand_scenarios(demand, seed=seed)
        weights = np.full(len(samples), 1.0 / len(samples), dtype=float)
        return samples, weights
    raise ValueError(f"Неизвестный режим risk_mode='{risk_mode}'.")
