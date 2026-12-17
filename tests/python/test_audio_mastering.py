import numpy as np
import pytest

from infernux.engine.audio_mastering import gramophone


@pytest.mark.parametrize("rate", [8000, 24000, 48000])
def test_gramophone_preserves_cue_positions_and_stereo_bypass(rate):
    source = np.zeros((2 * rate, 2), dtype=np.float32)
    positions = (rate // 4, 7 * rate // 4)
    source[list(positions)] = (.6, .4)
    np.testing.assert_array_equal(gramophone(source, rate, amount=0), source)
    master = gramophone(source, rate, amount=1)
    assert master.shape == source.shape
    np.testing.assert_array_equal(master[:, 0], master[:, 1])
    np.testing.assert_array_equal(master, gramophone(source, rate, amount=1))
    for pos in positions:
        radius = rate // 50
        local = np.abs(master[pos - radius:pos + radius, 0])
        assert local.max() > .01
        assert abs(local.argmax() - radius) <= rate * .0011
