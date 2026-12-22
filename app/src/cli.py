"""Консольный интерфейс (CLI) системы оптимизации вычислительного центра."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from .models import DataCenterProblem
from .orchestrator import DataCenterOptimizationSystem
from .validator import ValidationError, validate_problem, validate_raw_dict


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Оптимизация размещения и загрузки серверов в ЦОД (ГА + Симплекс + Метод ломаных)."
    )
    parser.add_argument("--input", "-i", required=True, help="Путь к входному JSON-файлу постановки задачи.")
    parser.add_argument("--output", "-o", default=None, help="Путь для сохранения JSON-отчёта и журнала расчёта.")
    parser.add_argument(
        "--risk-mode",
        choices=["expected", "minimax", "mean"],
        default=None,
        help="Переопределение режима учёта случайного спроса (expected / minimax / mean).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел (по умолчанию 42).")
    parser.add_argument("--pop-size", type=int, default=44, help="Размер популяции ГА (по умолчанию 44).")
    parser.add_argument("--generations", type=int, default=70, help="Максимум поколений ГА (по умолчанию 70).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not os.path.exists(args.input):
        print(f"Ошибка: входной файл '{args.input}' не найден.", file=sys.stderr)
        return 2

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        print(f"Ошибка синтаксиса JSON в файле '{args.input}': {exc}", file=sys.stderr)
        return 2

    if args.risk_mode is not None and isinstance(raw, dict):
        raw["risk_mode"] = args.risk_mode

    try:
        validate_raw_dict(raw)
        problem = DataCenterProblem.from_dict(raw)
        validate_problem(problem)
    except ValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    system = DataCenterOptimizationSystem()
    try:
        result = system.solve(
            problem,
            params={
                "seed": args.seed,
                "pop_size": args.pop_size,
                "generations": args.generations,
            },
        )
    except ValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    payload = {
        "input_summary": {
            "name": problem.name,
            "risk_mode": problem.risk_mode,
            "budget": problem.budget,
            "max_rack_units": problem.max_rack_units,
            "horizon_months": problem.horizon_months,
            "seed": args.seed,
        },
        "result": result.to_dict(),
    }

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    s1 = result.metadata["stage1_ga"]
    s3 = result.metadata["stage3_piyavskii"]
    cb = s1["cost_breakdown"]
    print("=" * 72)
    print(f"Задача: {problem.name}")
    print(f"Режим случайного спроса: {problem.risk_mode} | seed={args.seed}")
    print("-" * 72)
    print("Выбранный парк серверов n*:")
    for sid, cnt in result.variables["n_named"].items():
        print(f"  {sid:10s}: {cnt} шт.")
    print(f"Номинальная мощность: {s1['total_nominal_capacity']:.1f} усл. ед./с (эффективная: {s1['effective_capacity']:.1f})")
    print("Среднее распределение нагрузки x* (симплекс-метод):")
    for sid, load in result.variables["avg_allocation"].items():
        print(f"  {sid:10s}: {load:.2f} усл. ед./с")
    print(f"Ожидаемый дефицит s*: {result.variables['expected_deficit']:.4f} усл. ед./с")
    print(f"Останов: {s3['stop_reason']}, зазор: {s3['final_gap']:.6f}, допуск: {s3['eps']}")
    print(f"Найденный порог включения резерва theta*: {s3['theta_opt']:.4f} (L={s3['lipschitz_L']:.2f}, итераций={s3['iterations']})")
    print("-" * 72)
    print(f"CAPEX закупки:       {cb['capex']:10.2f} тыс. руб.")
    print(f"Idle OPEX (12 мес):  {cb['idle_opex']:10.2f} тыс. руб.")
    print(f"Dyn OPEX (ЛП):       {cb['dyn_opex']:10.2f} тыс. руб.")
    print(f"Штраф SLA:           {cb['sla_penalty']:10.2f} тыс. руб.")
    print(f"Потери резерва g(θ): {s3['reserve_loss']:10.2f} тыс. руб.")
    print(f"ИТОГО критерий F*:   {result.objective_value:10.2f} тыс. руб.")
    print("-" * 72)
    print(f"Допустимость: {'ДА (все ограничения выполнены)' if result.feasible else 'НЕТ'}")
    print(f"Итераций (ГА+ЛП+Лом): {result.iterations} | Время расчёта: {result.runtime_sec:.4f} с")
    if args.output:
        print(f"Журнал сохранён: {args.output}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
