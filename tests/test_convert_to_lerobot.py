import json

import h5py
import numpy as np
import pytest

# the converter needs packages that are not ManiSkill install requirements
for module in ["cv2", "pandas", "pyarrow"]:
    pytest.importorskip(module)

from mani_skill.trajectory.convert_to_lerobot import (  # noqa: E402
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    Args,
    main,
)


def _write_tiny_trajectory(traj_path, num_episodes=2, num_steps=5):
    rng = np.random.default_rng(0)
    with h5py.File(traj_path, "w") as f:
        for i in range(num_episodes):
            traj = f.create_group(f"traj_{i}")
            traj.create_dataset(
                "actions", data=rng.standard_normal((num_steps, 8)).astype(np.float32)
            )
            traj.create_dataset(
                "obs/agent/qpos",
                data=rng.standard_normal((num_steps + 1, 9)).astype(np.float32),
            )
    with open(traj_path.with_suffix(".json"), "w") as f:
        json.dump({"env_info": {"env_id": "PickCube-v1"}, "episodes": []}, f)


@pytest.fixture(scope="module")
def small_export(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("lerobot_export")
    traj_path = tmp_path / "trajectory.h5"
    _write_tiny_trajectory(traj_path)
    output_dir = tmp_path / "lerobot"
    assert main(Args(traj_path=str(traj_path), output_dir=str(output_dir))) == 0
    return output_dir


def test_small_export_writes_file_size_limits(small_export):
    """Exports smaller than 1 MiB used to write data_files_size_in_mb: 0
    (https://github.com/mani-skill/ManiSkill/issues/1529). The fields are
    per-file size limits, not measured sizes."""
    parquet_bytes = sum(
        f.stat().st_size for f in (small_export / "data").rglob("*.parquet")
    )
    assert 0 < parquet_bytes < 1024 * 1024

    with open(small_export / "meta" / "info.json") as f:
        info = json.load(f)
    assert info["data_files_size_in_mb"] == DEFAULT_DATA_FILE_SIZE_IN_MB
    assert info["video_files_size_in_mb"] == DEFAULT_VIDEO_FILE_SIZE_IN_MB


def test_small_export_loads_with_lerobot(small_export):
    # lerobot >= 0.7 only pulls in `datasets` with the lerobot[dataset] extra
    pytest.importorskip("datasets")
    LeRobotDataset = pytest.importorskip(
        "lerobot.datasets.lerobot_dataset"
    ).LeRobotDataset

    dataset = LeRobotDataset("local/tiny", root=small_export, download_videos=False)
    assert dataset.num_episodes == 2
    assert dataset.num_frames == 10
    assert tuple(dataset[0]["action"].shape) == (8,)
