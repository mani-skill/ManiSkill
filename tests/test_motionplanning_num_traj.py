import argparse
import importlib
import sys
import types

import pytest

RUNNERS = ["panda", "so100", "xarm6"]


class FakePool:
    """records what each worker would be asked to do instead of starting processes"""

    calls = []

    def __init__(self, num_procs):
        pass

    def starmap(self, fn, proc_args):
        FakePool.calls = list(proc_args)
        return [f"traj.{i}.h5" for i in range(len(proc_args))]

    def close(self):
        pass


def load_runner(name, monkeypatch):
    # the solutions need mplib, which the dispatch logic does not use
    solutions = types.ModuleType(f"mani_skill.examples.motionplanning.{name}.solutions")

    def stub_solution(attr):
        if not attr.startswith("solve"):
            raise AttributeError(attr)
        return lambda *args, **kwargs: None

    solutions.__getattr__ = stub_solution
    monkeypatch.setitem(sys.modules, solutions.__name__, solutions)
    module_name = f"mani_skill.examples.motionplanning.{name}.run"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    run = importlib.import_module(module_name)
    # registered through monkeypatch so the stubbed runner is dropped after the test
    monkeypatch.setitem(sys.modules, module_name, run)
    FakePool.calls = []
    monkeypatch.setattr(run.mp, "Pool", FakePool)
    monkeypatch.setattr(run, "merge_trajectories", lambda *args: None)
    monkeypatch.setattr(run.os, "remove", lambda path: None)
    return run


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("num_traj,num_procs", [(10, 3), (12, 4), (1000, 7)])
def test_workers_cover_every_trajectory(runner, num_traj, num_procs, monkeypatch):
    run = load_runner(runner, monkeypatch)
    run.main(argparse.Namespace(num_traj=num_traj, num_procs=num_procs))

    counts = [args.num_traj for args, _, _ in FakePool.calls]
    assert sum(counts) == num_traj
    assert max(counts) - min(counts) <= 1
    if num_traj % num_procs == 0:
        assert counts == [num_traj // num_procs] * num_procs
    # without retries each worker runs seeds start_seed .. start_seed + count - 1
    seeds = [
        seed
        for (args, _, start) in FakePool.calls
        for seed in range(start, start + args.num_traj)
    ]
    assert seeds == list(range(num_traj))
