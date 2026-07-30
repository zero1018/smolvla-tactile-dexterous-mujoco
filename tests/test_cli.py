import os
from pathlib import Path

from dexvla_mujoco import cli


def test_mjpython_environment_exposes_project_package(monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)

    environment = cli._mjpython_environment()

    package_root = str(Path(cli.__file__).resolve().parents[1])
    assert environment["DEXVLA_MJPYTHON"] == "1"
    assert package_root in environment["PYTHONPATH"].split(os.pathsep)
