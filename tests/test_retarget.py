import numpy as np
import pytest

from dexvla_mujoco.hug_bridge import load_hug_prediction
from dexvla_mujoco.perception import PinholeCamera
from dexvla_mujoco.retarget import MANO_FINGERS, ManoToProxyHandRetargeter


def straight_hand_landmarks():
    points = np.zeros((21, 3), dtype=np.float64)
    for finger_index, indices in enumerate(MANO_FINGERS.values()):
        y = (finger_index - 2) * 0.02
        for segment, index in enumerate(indices[1:], start=1):
            points[index] = [segment * 0.025, y, 0.0]
    return points


def test_mano_retarget_has_20_bounded_joints():
    result = ManoToProxyHandRetargeter().retarget(straight_hand_landmarks(), np.eye(4))
    assert result.hand_joint_targets.shape == (20,)
    assert result.actuated_joint_targets.shape == (16,)
    assert np.all(np.isfinite(result.hand_joint_targets))
    np.testing.assert_allclose(result.hand_joint_targets[7], result.hand_joint_targets[6])
    np.testing.assert_allclose(result.hand_joint_targets[11], result.hand_joint_targets[10])
    assert np.isfinite(result.residual)


def test_hug_pickle_requires_explicit_trust(tmp_path):
    camera = PinholeCamera(2, 2, 1, 1, 1, 1, np.eye(4))
    with pytest.raises(ValueError, match="pickle"):
        load_hug_prediction(tmp_path / "prediction.pkl", camera)
