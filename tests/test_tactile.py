import numpy as np

from dexvla_mujoco.tactile import TactileProcessor, TactileSafetyFilter


def test_tactile_processor_bounds_and_contact():
    processor = TactileProcessor(force_limit_n=10.0, smoothing=1.0)
    reading = processor.update(np.array([0.0, 0.1, 5.0, 10.0, 20.0]))
    np.testing.assert_allclose(reading.normalized, [0.0, 0.01, 0.5, 1.0, 1.0])
    assert reading.in_contact.tolist() == [False, True, True, True, True]
    assert reading.over_limit


def test_safety_filter_blocks_closure():
    processor = TactileProcessor(force_limit_n=1.0, smoothing=1.0)
    reading = processor.update(np.ones(5))
    previous = np.zeros(22, dtype=np.float32)
    proposed = np.ones(22, dtype=np.float32)
    safe, intervened = TactileSafetyFilter()(proposed, previous, reading)
    assert intervened
    np.testing.assert_allclose(safe[:6], 1.0)
    for spread in (6, 10, 13, 16, 19):
        assert safe[spread] == 1.0
    for flex in ((7, 8, 9), (11, 12), (14, 15), (17, 18), (20, 21)):
        assert np.all(safe[list(flex)] <= 0.0)


def test_safety_filter_hysteresis_is_per_finger():
    processor = TactileProcessor(force_limit_n=10.0, smoothing=1.0)
    safety = TactileSafetyFilter()
    previous = np.zeros(22, dtype=np.float32)
    proposed = np.ones(22, dtype=np.float32)

    hot = processor.update(np.array([12.0, 0, 0, 0, 0]))
    safe, intervened = safety(proposed, previous, hot)
    assert intervened
    assert np.all(safe[7:10] < 0)
    np.testing.assert_allclose(safe[11:13], 1.0)

    warm = processor.update(np.array([8.0, 0, 0, 0, 0]))
    _, intervened = safety(proposed, previous, warm)
    assert intervened

    cool = processor.update(np.array([4.0, 0, 0, 0, 0]))
    safe, intervened = safety(proposed, previous, cool)
    assert not intervened
    np.testing.assert_allclose(safe, proposed)
