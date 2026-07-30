import mujoco
import numpy as np

from dexvla_mujoco import DexVLAMujocoEnv


def test_env_reset_step_and_rgbd():
    env = DexVLAMujocoEnv()
    try:
        observation, info = env.reset(seed=7)
        assert env.action_dim == 22
        assert env.arm_dofs == 6
        assert observation["observation.state"].shape == (31,)
        assert observation["observation.tactile"].shape == (5,)
        assert observation["observation.images.overhead"].shape == (256, 256, 3)
        assert info["step"] == 0
        next_observation, reward, terminated, truncated, info = env.step(
            np.zeros(22, dtype=np.float32)
        )
        assert np.isfinite(reward)
        assert not terminated
        assert not truncated
        assert info["step"] == 1
        assert all(np.all(np.isfinite(value)) for value in next_observation.values())
        rgb, depth = env.render_rgbd("overhead")
        assert rgb.shape == (256, 256, 3)
        assert depth.shape == (256, 256)
        assert np.all(np.isfinite(depth))
    finally:
        env.close()


def test_reset_is_seed_deterministic():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=11)
        first = env.object_position
        env.reset(seed=11)
        second = env.object_position
        np.testing.assert_allclose(first, second)
    finally:
        env.close()


def test_reset_restores_domain_randomization_baseline():
    env = DexVLAMujocoEnv()
    try:
        env.model.body_mass[env._object_body_id] = 99.0
        env.model.geom_friction[env._object_geom_id] = [9.0, 9.0, 9.0]
        env.reset(seed=3)
        assert env.model.body_mass[env._object_body_id] < 1.0
        assert env.model.geom_friction[env._object_geom_id, 0] < 2.0
    finally:
        env.close()


def test_instability_truncates_inside_step():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        env.data.qvel[:] = 1e4
        _, _, terminated, truncated, info = env.step(np.zeros(22, dtype=np.float32))
        assert not terminated
        assert truncated
        assert info["failure_reason"] == "unstable_simulation"
    finally:
        env.close()


def test_rm65_wrist_joints_contribute_to_orientation():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        jacp = np.zeros((3, env.model.nv))
        jacr = np.zeros((3, env.model.nv))
        mujoco.mj_jacSite(env.model, env.data, jacp, jacr, env._palm_site_id)
        wrist_columns = env.actuator_dof_adr[3:6]
        assert np.all(np.linalg.norm(jacr[:, wrist_columns], axis=0) > 0.99)
    finally:
        env.close()


def test_gaia20_has_20_physical_and_16_actuated_hand_joints():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        hand_joint_names = [
            mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, index)
            for index in range(env.model.njnt)
            if (
                mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, index)
                or ""
            ).startswith("right_")
        ]
        assert len(hand_joint_names) == 20
        assert env.action_dim - env.arm_dofs == 16
        assert env.model.neq == 4
    finally:
        env.close()


def test_gaia_hand_extends_away_from_rm65_parent_link():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        link6_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "rm_link6"
        )
        link5_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "rm_link5"
        )
        hand_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, "right_base_link"
        )
        link6_rotation = env.data.xmat[link6_id].reshape(3, 3)
        link6_origin = env.data.xpos[link6_id]
        inbound = link6_rotation.T @ (env.data.xpos[link5_id] - link6_origin)
        outbound = link6_rotation.T @ (env.palm_position - link6_origin)
        mount = link6_rotation.T @ (env.data.xpos[hand_id] - link6_origin)
        assert np.dot(inbound, outbound) < 0
        np.testing.assert_allclose(mount, np.zeros(3), atol=1e-5)
    finally:
        env.close()


def test_wrist_camera_faces_workspace_after_flange_mount():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        camera_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist"
        )
        camera_rotation = env.data.cam_xmat[camera_id].reshape(3, 3)
        optical_axis = -camera_rotation[:, 2]
        to_object = env.object_position - env.data.cam_xpos[camera_id]
        distance = np.linalg.norm(to_object)
        alignment = np.dot(optical_axis, to_object / distance)
        assert distance < 0.35
        assert alignment > 0.90
    finally:
        env.close()


def test_wrist_camera_is_not_occluded_by_hand():
    env = DexVLAMujocoEnv()
    try:
        observation, _ = env.reset(seed=0)
        wrist_image = observation["observation.images.wrist"]
        saturated_white = np.all(wrist_image > 245, axis=2)
        assert float(np.mean(saturated_white)) < 0.70
        assert float(np.std(wrist_image)) > 20.0
    finally:
        env.close()


def test_initial_hand_starts_clear_of_object():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        assert np.linalg.norm(env.palm_position - env.object_position) > 0.20
        assert not np.any(env.tactile_reading.in_contact)
    finally:
        env.close()


def test_robot_base_sits_on_table():
    env = DexVLAMujocoEnv()
    try:
        env.reset(seed=0)
        table_id = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "table_top",
        )
        base_id = mujoco.mj_name2id(
            env.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "robot_base_geom",
        )
        table_surface_z = env.data.geom_xpos[table_id, 2] + env.model.geom_size[table_id, 2]
        base_bottom_z = env.data.geom_xpos[base_id, 2] - env.model.geom_size[base_id, 1]
        np.testing.assert_allclose(base_bottom_z, table_surface_z, atol=1e-8)
    finally:
        env.close()
