import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def run_motionplanning(monkeypatch, tmp_path):
    """Run the real dispatch and retry loops with a deterministic solver and recorder."""

    def run(
        robot,
        workers,
        trajectories,
        failed_seeds,
        *,
        only_count_success=True,
        unsuccessful_seeds=(),
    ):
        attempts = []
        progress = []

        class Recorder:
            def __init__(self, env, *, output_dir, trajectory_name, **kwargs):
                self.path = Path(output_dir, f"{trajectory_name}.h5")
                self._h5_file = SimpleNamespace(filename=str(self.path))
                self.seeds = []

            def flush_trajectory(self, save=True):
                if save:
                    self.seeds.append(self.seed)

            def close(self):
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.touch()
                self.path.with_suffix(".json").write_text(json.dumps(self.seeds))

        def solve(recorder, seed, debug, vis):
            attempts.append(seed)
            if len(attempts) > 2 * trajectories:
                pytest.fail("The generator exceeded the expected number of attempts")
            recorder.seed = seed
            if seed in failed_seeds:
                return -1
            return [
                {
                    "success": np.array(seed not in unsuccessful_seeds),
                    "elapsed_steps": np.array(1),
                }
            ]

        def merge(output, inputs):
            seeds = []
            for source in inputs:
                seeds.extend(json.loads(Path(source).with_suffix(".json").read_text()))
            Path(output).with_suffix(".json").write_text(json.dumps(seeds))

        def stub_module(name, **attrs):
            module = ModuleType(name)
            vars(module).update(attrs)
            monkeypatch.setitem(sys.modules, name, module)

        def get_solution(name):
            if name.startswith("solve"):
                return solve
            raise AttributeError(name)

        class InProcessPool:
            def __init__(self, processes):
                pass

            def starmap(self, fn, arguments):
                return [fn(*args) for args in arguments]

            def close(self):
                pass

        class Progress:
            def __init__(self, *args, **kwargs):
                pass

            def update(self, count):
                pass

            def set_postfix(self, metrics):
                progress.append(metrics)

            @staticmethod
            def write(message):
                pass

        stub_module("mani_skill.utils.wrappers.record", RecordEpisode=Recorder)
        stub_module("mani_skill.trajectory.merge_trajectory", merge_trajectories=merge)
        planning_module = f"mani_skill.examples.motionplanning.{robot}"
        stub_module(f"{planning_module}.solutions", __getattr__=get_solution)

        root = Path(__file__).resolve().parents[1]
        path = root / "mani_skill" / "examples" / "motionplanning" / robot / "run.py"
        spec = importlib.util.spec_from_file_location(f"test_{robot}_runner", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        monkeypatch.setattr(runner.gym, "make", lambda *args, **kwargs: object())
        monkeypatch.setattr(runner.mp, "Pool", InProcessPool)
        monkeypatch.setattr(runner, "tqdm", Progress)
        argv = [
            str(path),
            "--record-dir",
            str(tmp_path),
            "--traj-name",
            "seed-test",
            "--num-traj",
            str(trajectories),
            "--num-procs",
            str(workers),
        ]
        if only_count_success:
            argv.append("--only-count-success")
        monkeypatch.setattr(sys, "argv", argv)
        runner.main(runner.parse_args())
        (recording,) = tmp_path.glob("*/motionplanning/*.json")
        return attempts, json.loads(recording.read_text()), progress

    return run


@pytest.mark.parametrize("robot", ["panda", "so100", "xarm6"])
@pytest.mark.parametrize("workers", [2, 3])
def test_parallel_motionplanning_records_unique_seeds_after_retry(
    run_motionplanning, robot, workers
):
    count = workers * 2
    attempts, recorded, _ = run_motionplanning(robot, workers, count, failed_seeds={0})

    assert len(recorded) == count
    assert len(set(attempts)) == len(attempts), attempts
    assert 0 not in recorded
    assert len(set(recorded)) == len(recorded), recorded


@pytest.mark.parametrize(
    "robot, start_seed", [("panda", 0), ("so100", 9), ("xarm6", 0)]
)
def test_single_worker_motionplanning_retries_with_consecutive_seeds(
    run_motionplanning, robot, start_seed
):
    attempts, recorded, _ = run_motionplanning(
        robot, workers=1, trajectories=2, failed_seeds={start_seed}
    )

    assert attempts == [start_seed, start_seed + 1, start_seed + 2]
    assert recorded == [start_seed + 1, start_seed + 2]


@pytest.mark.parametrize("robot", ["panda", "so100", "xarm6"])
def test_parallel_motionplanning_retries_keep_worker_seed_streams_disjoint(
    run_motionplanning, robot
):
    attempts, recorded, progress = run_motionplanning(
        robot, workers=2, trajectories=4, failed_seeds={0}
    )

    assert attempts == [0, 2, 4, 1, 3]
    assert recorded == [2, 4, 1, 3]
    assert [
        metrics["failed_motion_plan_rate"] for metrics in progress
    ] == pytest.approx([1 / 2, 1 / 3, 0, 0])


@pytest.mark.parametrize(
    "robot, start_seed", [("panda", 0), ("so100", 9), ("xarm6", 0)]
)
@pytest.mark.parametrize("workers", [1, 2, 3])
def test_motionplanning_default_counts_failed_plans_without_retry(
    run_motionplanning, robot, start_seed, workers
):
    first_seed = start_seed if workers == 1 else 0
    attempts, recorded, progress = run_motionplanning(
        robot,
        workers=workers,
        trajectories=workers * 2,
        failed_seeds={first_seed},
        only_count_success=False,
    )

    expected = (
        [start_seed, start_seed + 1]
        if workers == 1
        else [
            worker + attempt * workers
            for worker in range(workers)
            for attempt in range(2)
        ]
    )
    assert attempts == expected
    assert recorded == expected
    assert progress[0]["failed_motion_plan_rate"] == 1
    assert progress[0]["avg_episode_length"] == 0
    assert progress[0]["max_episode_length"] == 0
    assert progress[1]["failed_motion_plan_rate"] == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    "robot, start_seed", [("panda", 0), ("so100", 9), ("xarm6", 0)]
)
@pytest.mark.parametrize("only_count_success", [False, True])
def test_motionplanning_failed_plan_rate_counts_attempts(
    run_motionplanning, robot, start_seed, only_count_success
):
    attempts, recorded, progress = run_motionplanning(
        robot,
        workers=1,
        trajectories=2 if only_count_success else 4,
        failed_seeds={start_seed},
        unsuccessful_seeds={start_seed + 1},
        only_count_success=only_count_success,
    )

    assert attempts == list(range(start_seed, start_seed + 4))
    assert recorded == (attempts[2:] if only_count_success else attempts)
    expected_rates = [1 / 3, 1 / 4] if only_count_success else [1, 1 / 2, 1 / 3, 1 / 4]
    assert [
        metrics["failed_motion_plan_rate"] for metrics in progress
    ] == pytest.approx(expected_rates)
    assert progress[-1]["success_rate"] == pytest.approx(1 / 2)
