"""OP01 metadata and compatibility entry points for the shared weekly runner."""
from runner import weekly

TASK_KEY = "op01_f32_weekly_v2"
TASK = weekly.WeeklyTask(TASK_KEY, "OP01", ("a", "b"), ("N",), ("A04", "A05"), 1e-6, 1e-6)
TASK_DIR = TASK.directory


def load_contract(scope="dcu"):
    return weekly.load_contract(TASK, scope)


def prepare_inputs(rows, directory):
    return weekly.prepare_inputs(TASK, rows, directory)


def check_call(function, a, b, *, atol, rtol):
    return weekly.check_call(TASK, function, (a, b), atol=atol, rtol=rtol)


def check_lifecycle(function, a, b, *, atol, rtol):
    return weekly.check_lifecycle(TASK, function, (a, b), atol=atol, rtol=rtol)


def run_request(request_path):
    return weekly.run_request(TASK, request_path)
