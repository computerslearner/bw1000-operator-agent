"""OP02 task metadata and unary entry points for the shared weekly runner."""
from runner import weekly

TASK_KEY = "op02_f32_weekly_v2"
TASK = weekly.WeeklyTask(TASK_KEY, "OP02", ("x",), ("M","N"), ("R04","R06"),
                         1e-3, 1e-5, row_output=True)
TASK_DIR = TASK.directory


def load_contract(scope="dcu"):
    return weekly.load_contract(TASK,scope)


def prepare_inputs(rows,directory):
    return weekly.prepare_inputs(TASK,rows,directory)


def check_call(function,x,*,atol,rtol):
    return weekly.check_call(TASK,function,(x,),atol=atol,rtol=rtol)


def check_lifecycle(function,x,*,atol,rtol):
    return weekly.check_lifecycle(TASK,function,(x,),atol=atol,rtol=rtol)


def run_request(request_path):
    return weekly.run_request(TASK,request_path)
