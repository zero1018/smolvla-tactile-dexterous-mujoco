import numpy as np

from dexvla_mujoco.perception import PinholeCamera


def test_unproject_center_pixel():
    camera = PinholeCamera(
        width=3,
        height=3,
        fx=2.0,
        fy=2.0,
        cx=1.0,
        cy=1.0,
        t_world_cv=np.eye(4),
    )
    depth = np.zeros((3, 3), dtype=np.float32)
    depth[1, 1] = 2.0
    points, pixels = camera.unproject(depth)
    np.testing.assert_allclose(points, [[0.0, 0.0, 2.0]])
    np.testing.assert_array_equal(pixels, [[1, 1]])


def test_camera_pose_composition():
    transform = np.eye(4)
    transform[:3, 3] = [1.0, 2.0, 3.0]
    camera = PinholeCamera(2, 2, 1, 1, 1, 1, transform)
    world = camera.cv_pose_to_world([0, 0, 2], np.eye(3))
    np.testing.assert_allclose(world[:3, 3], [1, 2, 5])
