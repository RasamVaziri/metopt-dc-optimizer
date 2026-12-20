"""Веб-сервер игровой обучающей системы «Оптимизатор ЦОД» (stdlib http.server + решатели src.*)."""

from __future__ import annotations

import math
import argparse
import dataclasses
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List
import numpy as np

from .demand import build_scenario_weights
from .genetic import GeneticServerOptimizer
from .models import DataCenterProblem
from .orchestrator import DataCenterOptimizationSystem, build_reserve_loss_function
from .piyavskii import OneDimLipschitzProblem, PiyavskiiOptimizer
from .validator import ValidationError, validate_problem

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATIC_INDEX = os.path.join(APP_DIR, "static", "index.html")
DEFAULT_DATA = os.path.join(APP_DIR, "data", "example_dc.json")


def _evaluate_player_plan(problem: DataCenterProblem, n: List[int], theta: float, seed: int = 42) -> Dict[str, Any]:
    ga = GeneticServerOptimizer()
    scenarios, weights = build_scenario_weights(problem.demand, problem.risk_mode, seed=seed)
    counts = np.array(n, dtype=int)

    capex = float(sum(s.capex * int(ni) for s, ni in zip(problem.servers, counts)))
    racks = int(sum(s.rack_units * int(ni) for s, ni in zip(problem.servers, counts)))
    nom_cap = float(sum(s.capacity * int(ni) for s, ni in zip(problem.servers, counts)))
    eff_cap = nom_cap * problem.max_utilization

    violations: List[str] = []
    if capex > problem.budget + 1e-6:
        violations.append(f"Превышен бюджет: {capex:.0f} > {problem.budget:.0f} тыс. руб.")
    if racks > problem.max_rack_units:
        violations.append(f"Превышена ёмкость стоек: {racks} U > {problem.max_rack_units} U.")
    if eff_cap < problem.demand.min_demand - 1e-6:
        violations.append(f"Эффективная мощность {eff_cap:.1f} меньше минимального спроса {problem.demand.min_demand:.1f}.")
    for s, ni in zip(problem.servers, counts):
        if int(ni) > s.max_count:
            violations.append(f"Серверов {s.name} больше лимита ({ni} > {s.max_count}).")
    if not (problem.reserve.theta_min <= theta <= problem.reserve.theta_max):
        violations.append(f"Порог резерва θ={theta:.3f} вне [{problem.reserve.theta_min}, {problem.reserve.theta_max}].")

    ev = ga.evaluate_configuration(counts, problem, scenarios, weights)
    g_fn = build_reserve_loss_function(problem, max(nom_cap, 1.0), scenarios, weights)
    reserve_loss = float(g_fn(float(theta))) if nom_cap > 0 else 1e5
    total = float(ev["total_cost"] + reserve_loss)

    return {
        "feasible": len(violations) == 0,
        "violations": violations,
        "capex": round(capex, 2),
        "racks_used": racks,
        "nominal_capacity": round(nom_cap, 2),
        "effective_capacity": round(eff_cap, 2),
        "idle_opex": round(ev["idle_opex"], 2),
        "dyn_opex": round(ev["dyn_opex"], 2),
        "sla_penalty": round(ev["sla_penalty"], 2),
        "expected_deficit": round(ev["expected_deficit"], 3),
        "reserve_loss": round(reserve_loss, 2),
        "total_cost": round(total, 2),
        "avg_allocation": {
            s.server_id: round(float(val), 2)
            for s, val in zip(problem.servers, ev["avg_allocation"])
        },
    }


def _piyavskii_curve_payload(problem: DataCenterProblem, n: List[int], seed: int = 42) -> Dict[str, Any]:
    scenarios, weights = build_scenario_weights(problem.demand, problem.risk_mode, seed=seed)
    nom_cap = float(sum(s.capacity * int(ni) for s, ni in zip(problem.servers, n)))
    nom_cap = max(nom_cap, 100.0)
    g_fn = build_reserve_loss_function(problem, nom_cap, scenarios, weights)
    a, b = problem.reserve.theta_min, problem.reserve.theta_max
    L = PiyavskiiOptimizer.estimate_lipschitz(g_fn, a, b, grid_n=100, safety=1.35)
    grid = np.linspace(a, b, 120)
    vals = [round(float(g_fn(float(t))), 3) for t in grid]
    opt = PiyavskiiOptimizer().solve(
        OneDimLipschitzProblem(func=g_fn, a=a, b=b, lipschitz_const=L, var_name="theta"),
        params={"eps": 0.1, "max_iter": 80},
    )
    return {
        "a": a,
        "b": b,
        "L": round(L, 2),
        "grid_x": [round(float(t), 5) for t in grid],
        "grid_y": vals,
        "opt_theta": opt.variables["theta"],
        "opt_val": round(opt.objective_value, 3),
    }


class GameHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # чистый вывод в консоль

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            with open(STATIC_INDEX, "rb") as f:
                data = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/api/problem":
            prob = DataCenterProblem.load_json(DEFAULT_DATA)
            self._send_json({"problem": prob.to_dict()})
            return

        self._send_json({"error": "Маршрут не найден"}, status=404)

    def do_POST(self) -> None:
        try:
            body = self._read_json()
            prob = DataCenterProblem.load_json(DEFAULT_DATA)
            if not isinstance(body, dict):
                raise ValidationError(["Ожидается JSON-объект"])
            if body.get("risk_mode", prob.risk_mode) not in ("expected", "mean", "minimax"):
                raise ValidationError(["Неизвестный risk_mode"])
            for field in ("n", "player_n"):
                if field in body:
                    counts = body[field]
                    if (not isinstance(counts, list) or len(counts) != len(prob.servers)
                            or any(type(x) is not int or x < 0 for x in counts)):
                        raise ValidationError([f"{field}: нужны {len(prob.servers)} неотрицательных целых чисел"])
            if ("player_theta" in body) != ("player_n" in body):
                raise ValidationError(["Передайте player_n и player_theta вместе"])
            for key in ("theta", "player_theta", "budget"):
                if key in body and (type(body[key]) not in (float, int) or not math.isfinite(body[key])):
                    raise ValidationError([f"{key}: требуется конечное число"])
            if "seed" in body and (type(body["seed"]) is not int or body["seed"] < 0):
                raise ValidationError(["seed: требуется неотрицательное целое число"])
            risk_mode = str(body.get("risk_mode", prob.risk_mode))
            if risk_mode in ("expected", "minimax", "mean"):
                prob = dataclasses.replace(prob, risk_mode=risk_mode)
            if "budget" in body:
                prob = dataclasses.replace(prob, budget=float(body["budget"]))
            validate_problem(prob)

            if self.path == "/api/evaluate":
                n = body.get("n", [0] * len(prob.servers))
                theta = float(body.get("theta", 0.80))
                seed = int(body.get("seed", 42))
                res = _evaluate_player_plan(prob, n, theta, seed=seed)
                self._send_json(res)
                return

            if self.path == "/api/solve":
                seed = int(body.get("seed", 42))
                for param, minimum in (("pop_size", 3), ("generations", 1)):
                    if param in body and (type(body[param]) is not int or body[param] < minimum):
                        raise ValidationError([f"{param}: требуется целое число от {minimum}"])
                pop_size = int(body.get("pop_size", 40))
                generations = int(body.get("generations", 60))
                sys_opt = DataCenterOptimizationSystem()
                sol = sys_opt.solve(prob, params={"seed": seed, "pop_size": pop_size, "generations": generations})
                payload = sol.to_dict()
                if "player_n" in body and "player_theta" in body:
                    player = _evaluate_player_plan(prob, body["player_n"], float(body["player_theta"]), seed=seed)
                    gap_pct = (
                        ((player["total_cost"] - sol.objective_value) / sol.objective_value) * 100.0
                        if sol.objective_value > 0
                        else 0.0
                    )
                    score = max(0, min(100, round(100.0 - max(0.0, gap_pct) * 3.0))) if player["feasible"] else 0
                    payload["comparison"] = {
                        "player": player,
                        "gap_percent": round(gap_pct, 2),
                        "player_score": score,
                    }
                self._send_json(payload)
                return

            if self.path == "/api/piyavskii_curve":
                n = body.get("n", [0, 2, 3, 4])
                seed = int(body.get("seed", 42))
                self._send_json(_piyavskii_curve_payload(prob, n, seed=seed))
                return

            self._send_json({"error": "Неизвестный API-маршрут"}, status=404)
        except (ValidationError, json.JSONDecodeError, UnicodeDecodeError, OverflowError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": f"Внутренняя ошибка: {exc}"}, status=500)


def run_server(host: str = "127.0.0.1", port: int = 8050) -> None:
    server = ThreadingHTTPServer((host, port), GameHTTPHandler)
    print(f"Игровая система «Оптимизатор ЦОД» запущена: http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера.")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Веб-сервер игровой обучающей системы «Оптимизатор ЦОД».")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    run_server(args.host, args.port)
