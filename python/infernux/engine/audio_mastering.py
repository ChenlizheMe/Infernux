"""Offline effects for authoring engine audio clips from normalized PCM."""

import numpy as np


def _horn_kernel(rate):
    # An odd, symmetric FIR keeps speech transients on their original time marks.
    half = max(16, round(rate * .009))
    taps = np.arange(-half, half + 1)
    window = np.kaiser(len(taps), 7)

    def lowpass(hz):
        cutoff = 2 * hz / rate
        impulse = cutoff * np.sinc(cutoff * taps) * window
        return impulse / impulse.sum()

    band = lowpass(3450) - lowpass(230)
    presence = lowpass(1770) - lowpass(870)
    return (band + .46 * presence).astype(np.float32)


def gramophone(samples, sample_rate: int, *, amount: float = .85) -> np.ndarray:
    """Master mono or stereo floating-point PCM, keeping its rate and frame count.

    Axis zero is time. Amount blends the original recording with a mono horn,
    mild mechanical speed variation, and a repeatable shellac surface texture.
    """
    pcm = np.asarray(samples)
    if pcm.ndim not in (1, 2) or (pcm.ndim == 2 and pcm.shape[1] not in (1, 2)):
        raise ValueError("Expected mono or stereo PCM with frames on axis zero")
    if not np.issubdtype(pcm.dtype, np.floating) or not np.isfinite(pcm).all():
        raise ValueError("PCM samples must be finite floating-point values")
    if sample_rate < 8000 or not 0 <= amount <= 1:
        raise ValueError("Expected at least 8000 Hz and an amount between zero and one")
    pcm = pcm.astype(np.float32, copy=False)
    count = len(pcm)
    if count == 0 or amount == 0:
        return pcm.copy()
    mono = pcm if pcm.ndim == 1 else pcm.mean(axis=1)
    rms = float(np.sqrt(np.mean(np.square(mono), dtype=np.float64)))
    if not rms:
        return pcm * (1 - amount)

    # 78 rpm is 1.3 revolutions/second. The sampling displacement oscillates
    # about zero, so a long cue cannot drift relative to its picture or captions.
    index = np.arange(count, dtype=np.float64)
    phase = (2 * np.pi / sample_rate) * index
    delay = .00084 * np.sin(1.3 * phase) + .000075 * np.sin(6.37 * phase)
    groove = np.interp(index + sample_rate * delay, index, mono).astype(np.float32)
    kernel = _horn_kernel(sample_rate)
    half = len(kernel) // 2
    horn = np.convolve(groove, kernel, mode="full")[half:half + count]
    horn = np.tanh(1.75 * horn)
    level = np.sqrt(np.mean(np.square(horn), dtype=np.float64))
    if level:
        # A subsonic-only input must not turn its residual stopband energy
        # into full-level speech. Normal programme material needs only a trim.
        horn *= min(rms / level, 1.5)

    rng = np.random.default_rng(78)
    surface = rng.standard_normal(count, dtype=np.float32) * min(.0024, .022 * rms)
    # Short, irregular needle ticks sit under the programme. Both the contact
    # and the following decay are filtered by the same acoustic horn as speech.
    at = rng.integers(0, count, size=rng.poisson(.95 * count / sample_rate))
    impulse = np.zeros(count, dtype=np.float32)
    np.add.at(impulse, at, rng.uniform(-1, 1, len(at)) * min(.055, .65 * rms))
    t = np.arange(max(2, round(.0035 * sample_rate))) / sample_rate
    tick = (np.exp(-t / .00052) * np.cos(2 * np.pi * 1920 * t)).astype(np.float32)
    surface += np.convolve(impulse, tick, mode="full")[:count]
    surface = np.convolve(surface, kernel, mode="full")[half:half + count]
    fade = min(count // 2, round(.055 * sample_rate))
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        surface[:fade] *= ramp
        surface[-fade:] *= ramp[::-1]
    horn += surface
    if pcm.ndim == 2:
        horn = horn[:, None]
    output = pcm * (1 - amount) + horn * amount
    peak = np.max(np.abs(output))
    if peak > .98:
        output *= .98 / peak
    return output
