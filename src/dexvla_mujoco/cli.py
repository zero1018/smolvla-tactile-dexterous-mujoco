from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import mujoco

from .collector import aggregate_metrics, rollout
from .config import load_config
from .control import ScriptedGraspExpert
from .dataset import LeRobotDatasetWriter, NativeDatasetWriter, validate_native_dataset
from .env import DexVLAMujocoEnv
from .hug_bridge import write_hug_capture
from .perception import PinholeCamera, desktop_graspnet_defaults
from .policy import SmolVLAPolicyAdapter, ZeroPolicy
from .training import format_command, smolvla_train_command
from .visualization import write_rgb_png


def _env(config_path: str | None) -> DexVLAMujocoEnv:
    config = load_config(config_path)
    return DexVLAMujocoEnv(config.environment, config.domain_randomization)


def _policy(name: str, env: DexVLAMujocoEnv, model_path: str | None, device: str):
    if name == "expert":
        return ScriptedGraspExpert(env)
    if name == "zero":
        return ZeroPolicy(env.action_dim)
    if not model_path:
        raise ValueError("--model-path is required for --policy smolvla")
    return SmolVLAPolicyAdapter(model_path, env.task, device, env.action_dim)


def _mjpython_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["DEXVLA_MJPYTHON"] = "1"
    package_root = str(Path(__file__).resolve().parents[1])
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        os.pathsep.join((package_root, existing_pythonpath))
        if existing_pythonpath
        else package_root
    )
    return environment


def command_smoke(args: argparse.Namespace) -> int:
    env = _env(args.config)
    try:
        policy = ScriptedGraspExpert(env)
        _, metrics = rollout(env, policy, seed=args.seed, max_steps=args.steps, record=False)
        observation, _ = env.reset(seed=args.seed)
        result = {
            "mjcf": "ok",
            "nq": env.model.nq,
            "nv": env.model.nv,
            "action_dim": env.action_dim,
            "sensor_count": env.model.nsensor,
            "camera_count": env.model.ncam,
            "observation_shapes": {key: list(value.shape) for key, value in observation.items()},
            "rollout": metrics.__dict__,
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        env.close()


def command_view(args: argparse.Namespace) -> int:
    if platform.system() == "Darwin" and os.environ.get("DEXVLA_MJPYTHON") != "1":
        mjpython = shutil.which("mjpython")
        if mjpython is None:
            raise RuntimeError(
                "MuJoCo Viewer on macOS requires mjpython, but it was not found on PATH."
            )
        os.execve(
            mjpython,
            [mjpython, "-m", "dexvla_mujoco.cli", *sys.argv[1:]],
            _mjpython_environment(),
        )

    try:
        import mujoco.viewer as mj_viewer
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "MuJoCo Viewer is unavailable. Install the non-headless mujoco package "
            "and run this command in a desktop session."
        ) from exc

    env = _env(args.config)
    observation, _ = env.reset(seed=args.seed)
    policy = _policy(args.policy, env, args.model_path, args.device)
    policy.reset()
    episode = 0
    started = time.monotonic()
    frame_period = 1.0 / env.config.control_hz

    try:
        with mj_viewer.launch_passive(
            env.model,
            env.data,
            show_left_ui=True,
            show_right_ui=True,
        ) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.52, 0.0, 0.43]
            viewer.cam.distance = 1.25
            viewer.cam.azimuth = 145.0
            viewer.cam.elevation = -24.0
            if args.contacts:
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            viewer.sync()

            while viewer.is_running():
                tick = time.monotonic()
                action = policy.act(observation)
                observation, _, terminated, truncated, info = env.step(action)
                viewer.sync()

                if info["step"] % env.config.control_hz == 0:
                    print(
                        f"\repisode={episode} step={info['step']} "
                        f"contacts={info['contact_count']} "
                        f"lift={info['height_gain_m']:.3f}m",
                        end="",
                        flush=True,
                    )

                if terminated or truncated:
                    if args.once:
                        break
                    episode += 1
                    observation, _ = env.reset(seed=args.seed + episode)
                    policy.reset()

                if args.duration > 0 and time.monotonic() - started >= args.duration:
                    break
                remaining = frame_period / args.speed - (time.monotonic() - tick)
                if remaining > 0:
                    time.sleep(remaining)
        print()
        return 0
    finally:
        env.close()


def command_snapshot(args: argparse.Namespace) -> int:
    env = _env(args.config)
    try:
        observation, _ = env.reset(seed=args.seed)
        policy = ScriptedGraspExpert(env)
        policy.reset()
        for _ in range(args.steps):
            observation, _, terminated, truncated, _ = env.step(policy.act(observation))
            if terminated or truncated:
                break
        output = Path(args.output).expanduser()
        captures = {
            "overhead": write_rgb_png(
                output / "scene_overhead.png",
                observation["observation.images.overhead"],
            ),
            "wrist": write_rgb_png(
                output / "scene_wrist.png",
                observation["observation.images.wrist"],
            ),
        }
        print(
            json.dumps(
                {name: str(path.resolve()) for name, path in captures.items()},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        env.close()


def command_collect(args: argparse.Namespace) -> int:
    env = _env(args.config)
    policy = _policy(args.policy, env, args.model_path, args.device)
    if args.format == "native":
        writer = NativeDatasetWriter(
            args.output,
            overwrite=args.overwrite,
            state_dim=env.state_dim,
            action_dim=env.action_dim,
        )
    else:
        writer = LeRobotDatasetWriter(
            args.output,
            args.repo_id,
            env.config.control_hz,
            env.config.image_size,
            use_videos=not args.images,
            state_dim=env.state_dim,
            action_dim=env.action_dim,
        )
    metrics = []
    interrupted = False
    try:
        for index in range(args.episodes):
            episode, episode_metrics = rollout(
                env,
                policy,
                seed=args.seed + index,
                max_steps=args.max_steps,
                record=True,
            )
            assert episode is not None
            writer.write(episode)
            metrics.append(episode_metrics)
            print(
                f"episode={index} frames={episode_metrics.frames} "
                f"success={episode_metrics.success}"
            )
        print(json.dumps(aggregate_metrics(metrics), indent=2, ensure_ascii=False))
        return 0
    except KeyboardInterrupt:
        interrupted = True
        print("collection interrupted; completed episodes were preserved")
        return 130
    finally:
        writer.finalize(interrupted=interrupted)
        env.close()


def command_evaluate(args: argparse.Namespace) -> int:
    env = _env(args.config)
    policy = _policy(args.policy, env, args.model_path, args.device)
    try:
        metrics = [
            rollout(
                env,
                policy,
                seed=args.seed + index,
                max_steps=args.max_steps,
                record=False,
            )[1]
            for index in range(args.episodes)
        ]
        report = aggregate_metrics(metrics)
        output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(output, encoding="utf-8")
        print(output, end="")
        return 0
    finally:
        env.close()


def command_validate(args: argparse.Namespace) -> int:
    report = validate_native_dataset(args.dataset)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["valid"] else 1


def command_train(args: argparse.Namespace) -> int:
    command = smolvla_train_command(
        dataset_repo_id=args.repo_id,
        output_dir=args.output,
        model_path=args.model,
        steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
        wandb=args.wandb,
    )
    print(format_command(command))
    return 0


def command_graspnet_check(args: argparse.Namespace) -> int:
    baseline, checkpoint = desktop_graspnet_defaults()
    result = {
        "baseline_root": str(baseline),
        "baseline_exists": baseline.is_dir(),
        "checkpoint": str(checkpoint),
        "checkpoint_exists": checkpoint.is_file(),
        "note": "GraspNet is an optional research-only backend and is not redistributed.",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["baseline_exists"] and result["checkpoint_exists"] else 1


def command_hug_capture(args: argparse.Namespace) -> int:
    env = _env(args.config)
    try:
        env.reset(seed=args.seed)
        rgb, depth = env.render_rgbd(args.camera)
        height, width = depth.shape
        camera = PinholeCamera.from_mujoco(
            env.model, env.data, args.camera, width=width, height=height
        )
        capture = write_hug_capture(args.output, rgb, depth, camera)
        print(
            json.dumps(
                {key: str(value) for key, value in capture.__dict__.items()},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dexvla")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="compile MJCF and run a short rollout")
    smoke.add_argument("--config")
    smoke.add_argument("--steps", type=int, default=12)
    smoke.add_argument("--seed", type=int, default=0)
    smoke.set_defaults(func=command_smoke)

    view = subparsers.add_parser("view", help="open the interactive MuJoCo viewer")
    view.add_argument("--config")
    view.add_argument("--seed", type=int, default=0)
    view.add_argument("--policy", choices=("expert", "zero", "smolvla"), default="expert")
    view.add_argument("--model-path")
    view.add_argument("--device", default="cuda")
    view.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="seconds to run; 0 keeps the window open until it is closed",
    )
    view.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    view.add_argument("--once", action="store_true", help="stop after one episode")
    view.add_argument("--contacts", action="store_true", help="show contact points and forces")
    view.set_defaults(func=command_view)

    snapshot = subparsers.add_parser("snapshot", help="save overhead and wrist camera previews")
    snapshot.add_argument("--config")
    snapshot.add_argument("--seed", type=int, default=0)
    snapshot.add_argument(
        "--steps",
        type=int,
        default=20,
        help="expert control steps before capture; use 0 for the reset pose",
    )
    snapshot.add_argument("--output", default="previews")
    snapshot.set_defaults(func=command_snapshot)

    collect = subparsers.add_parser("collect", help="collect automated demonstrations")
    collect.add_argument("--config")
    collect.add_argument("--episodes", type=int, default=2)
    collect.add_argument("--max-steps", type=int, default=120)
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("--policy", choices=("expert", "zero", "smolvla"), default="expert")
    collect.add_argument("--model-path")
    collect.add_argument("--device", default="cuda")
    collect.add_argument("--format", choices=("native", "lerobot"), default="native")
    collect.add_argument("--output", default="datasets/smoke_npz")
    collect.add_argument("--repo-id", default="local/dexvla_visual_tactile_pick")
    collect.add_argument("--images", action="store_true", help="store images instead of videos")
    collect.add_argument("--overwrite", action="store_true")
    collect.set_defaults(func=command_collect)

    evaluate = subparsers.add_parser("evaluate", help="evaluate expert or SmolVLA")
    evaluate.add_argument("--config")
    evaluate.add_argument("--episodes", type=int, default=10)
    evaluate.add_argument("--max-steps", type=int, default=240)
    evaluate.add_argument("--seed", type=int, default=1000)
    evaluate.add_argument("--policy", choices=("expert", "zero", "smolvla"), default="expert")
    evaluate.add_argument("--model-path")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--output")
    evaluate.set_defaults(func=command_evaluate)

    validate = subparsers.add_parser("validate", help="validate a native dataset")
    validate.add_argument("dataset")
    validate.set_defaults(func=command_validate)

    train = subparsers.add_parser("train-command", help="print the Ubuntu SmolVLA command")
    train.add_argument("--repo-id", required=True)
    train.add_argument("--output", default="runs/smolvla")
    train.add_argument("--model", default="lerobot/smolvla_base")
    train.add_argument("--steps", type=int, default=20000)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--device", default="cuda")
    train.add_argument("--wandb", action="store_true")
    train.set_defaults(func=command_train)

    graspnet = subparsers.add_parser("graspnet-check", help="inspect the desktop backend")
    graspnet.set_defaults(func=command_graspnet_check)

    capture = subparsers.add_parser("hug-capture", help="write official HUG RGB-D inputs")
    capture.add_argument("--config")
    capture.add_argument("--output", default="runs/hug_capture")
    capture.add_argument("--camera", choices=("overhead", "wrist"), default="overhead")
    capture.add_argument("--seed", type=int, default=0)
    capture.set_defaults(func=command_hug_capture)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
