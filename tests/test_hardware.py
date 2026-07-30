import pytest

from dexvla_mujoco.hardware import HardwareNotConfigured


def test_hardware_placeholder_fails_closed():
    with pytest.raises(RuntimeError, match="disabled"):
        HardwareNotConfigured().connect()
