import numpy as np

from dexvla_mujoco.dataset import (
    EpisodeBuffer,
    NativeDatasetWriter,
    validate_native_dataset,
)


def fake_observation():
    return {
        "observation.images.overhead": np.zeros((8, 8, 3), dtype=np.uint8),
        "observation.images.wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        "observation.state": np.zeros(31, dtype=np.float32),
        "observation.tactile": np.zeros(5, dtype=np.float32),
    }


def test_native_dataset_roundtrip(tmp_path):
    episode = EpisodeBuffer(task="pick", seed=4)
    for step in range(2):
        episode.add(
            fake_observation(),
            np.zeros(22, dtype=np.float32),
            reward=0.0,
            terminated=False,
            truncated=step == 1,
            info={"success": False, "step": step + 1},
        )
    writer = NativeDatasetWriter(tmp_path / "dataset")
    writer.write(episode)
    report = validate_native_dataset(tmp_path / "dataset")
    assert report["valid"]
    assert report["episodes"] == 1
    assert report["frames"] == 2
