"""Execution backends used by candidate-space consumers."""
from agent.source_workflow import execute_stage


class HCUBackend:
    name = "hcu"
    version = 1

    def __call__(self, directory, task_key, candidate, plan, *, name, slot_fd):
        return execute_stage(
            directory, "runner.evaluate", "evaluate", "--task", task_key,
            "--candidate-id", candidate.id, "--scope", "all",
            "--block", str(plan["block"]), "--threads", str(plan["threads"]),
            name=name, maximum_attempts=1, slot_fd=slot_fd,
        )


hcu = HCUBackend()
