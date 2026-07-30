import struct

import numpy as np
import pytest

from dexvla_mujoco.visualization import write_rgb_png


def test_write_rgb_png(tmp_path):
    image = np.zeros((3, 5, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    path = write_rgb_png(tmp_path / "preview.png", image)
    payload = path.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", payload[16:24])
    assert (width, height) == (5, 3)


def test_write_rgb_png_rejects_invalid_image(tmp_path):
    with pytest.raises(ValueError, match="shape"):
        write_rgb_png(tmp_path / "bad.png", np.zeros((3, 5), dtype=np.uint8))
