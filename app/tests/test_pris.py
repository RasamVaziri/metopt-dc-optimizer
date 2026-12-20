import json
import math
import pytest
from src.web_game import GameHTTPHandler, DataCenterProblem, DEFAULT_DATA, _evaluate_player_plan
from src.experiments import exhaustive_verify


class Request:
    def __init__(self, route, body):
        self.path = route
        self._read_json = lambda: body

    def _send_json(self, payload, status=200):
        self.result = status, payload


def post(route, body):
    request = Request(route, body)
    GameHTTPHandler.do_POST(request)
    return request.result


@pytest.mark.parametrize("body", [
    {"n":[0,1,1]}, {"n":[0,1.1,1,6]}, {"n":[0,1,-1,6]},
    {"n":[True,1,1,6]}, {"risk_mode":"unknown"}, {"theta":float("nan")},
    {"player_n":[0,0,2,6]}, {"player_theta":0.86}, {"seed":-1}
])
def test_bad_input(body):
    assert post("/api/evaluate", body)[0] == 400


@pytest.mark.parametrize("body", [{"pop_size": 2}, {"generations": 0}, {"pop_size": "n/a"}])
def test_bad_solver_parameters(body):
    assert post("/api/solve", body)[0] == 400


def test_cost_and_constraints():
    status, data = post("/api/evaluate", {"n":[0,1,1,6],"theta":0.82,"seed":42})
    assert status == 200 and data["feasible"]
    assert data["total_cost"] == pytest.approx(5588.29, abs=0.01)
    for n, theta in [([10,8,3,6],0.8),([0,0,0,0],0.8),([0,1,1,6],1)]:
        assert not post("/api/evaluate", {"n":n,"theta":theta})[1]["feasible"]


def test_better_player_plan():
    status, sol = post("/api/solve", {"player_n":[0,0,2,6],"player_theta":0.86,
                                     "risk_mode":"expected","seed":42})
    comp = sol["comparison"]
    assert status == 200 and comp["player"]["feasible"]
    assert comp["player"]["total_cost"] == pytest.approx(5558.78, abs=.01)
    assert comp["gap_percent"] < 0 and comp["player_score"] == 100


def test_grid_against_simplex():
    problem = DataCenterProblem.load_json(DEFAULT_DATA)
    ref = exhaustive_verify(problem)
    assert ref["total_feasible_configs"] * ref["theta_count"] == 30072
    assert ref["scenarios"] == 200
    assert ref["grid_best_n"] == [0,0,2,6] and ref["grid_best_theta"] == 0.87
    player = _evaluate_player_plan(problem, ref["grid_best_n"], ref["grid_best_theta"])
    assert player["feasible"] and math.isclose(player["total_cost"], ref["grid_best_cost"], abs_tol=.0051)
