import numpy as np

from src.domain.radar_dsp import (
    SURROUND_51_ANGLES,
    SURROUND_71_ANGLES,
    compute_sector_energies,
    level_to_color,
    resolve_shape,
)

COMMON = dict(
    channels=2,
    sample_rate=48000,
    num_sectors=8,
    noise_floor=0.008,
    sensitivity=2.5,
    shape_mode="auto",
    last_surround_time=0.0,
    now=1.0,
    decay=0.84,
    levels=np.zeros(8, dtype=np.float32),
)


def test_level_to_color_bounds():
    assert level_to_color(0.0) == "#181d27"
    c = level_to_color(1.0)
    assert c.startswith("#") and len(c) == 7
    assert level_to_color(0.5) != level_to_color(0.0)


def test_silence_returns_zeros():
    samples = np.zeros((4800, 2), dtype=np.float32)
    levels, shape, _ = compute_sector_energies(samples, **COMMON)
    assert levels.shape == (8,)
    assert float(levels.max()) == 0.0


def test_tone_produces_levels():
    sr = 48000
    t = np.arange(sr * 0.5, dtype=np.float32) / sr
    mono = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    samples = np.stack([mono, mono], axis=1)
    levels, shape, _ = compute_sector_energies(samples, **COMMON)
    assert levels.shape == (8,)
    assert 0.0 <= float(levels.min()) and float(levels.max()) <= 1.0
    assert float(levels.max()) > 0.1


def test_resolve_shape_forced_modes():
    assert resolve_shape("circle", False, 0.0, 1.0) == "circle"
    assert resolve_shape("semicircle", False, 0.0, 1.0) == "semicircle"


def test_resolve_shape_auto_surround():
    assert resolve_shape("auto", True, 0.0, 1.0) == "circle"
    assert resolve_shape("auto", False, 0.0, 1.0) == "semicircle"


def test_surround_angle_maps():
    assert 0 in SURROUND_51_ANGLES and 5 in SURROUND_51_ANGLES
    assert 7 in SURROUND_71_ANGLES and 6 in SURROUND_71_ANGLES


def test_stereo_left_tone_peaks_left_sector():
    """Левый канал громче правого → пик в левых секторах."""
    sr = 48000
    t = np.arange(sr * 0.5, dtype=np.float32) / sr
    left = 0.6 * np.sin(2.0 * np.pi * 800.0 * t)
    right = 0.05 * np.sin(2.0 * np.pi * 800.0 * t)
    samples = np.stack([left, right], axis=1)
    levels, shape, _ = compute_sector_energies(samples, channels=2, sample_rate=sr,
        num_sectors=8, noise_floor=0.001, sensitivity=2.5, shape_mode="semicircle",
        last_surround_time=0.0, now=1.0, decay=0.84, levels=np.zeros(8, dtype=np.float32))
    assert int(levels.argmax()) in (0, 1), f"левый тон должен пикать в левых секторах, max в секторе {int(levels.argmax())}"


def test_71_rear_tone_peaks_back_sector():
    """Только тыловые каналы (BL/BR) → пик в заднем секторе (~180°)."""
    sr = 48000
    t = np.arange(sr * 0.5, dtype=np.float32) / sr
    tone = 0.6 * np.sin(2.0 * np.pi * 800.0 * t)
    samples = np.zeros((len(t), 8), dtype=np.float32)
    samples[:, 4] = tone  # BL
    samples[:, 5] = tone  # BR
    levels, shape, _ = compute_sector_energies(samples, channels=8, sample_rate=sr,
        num_sectors=8, noise_floor=0.001, sensitivity=2.5, shape_mode="circle",
        last_surround_time=0.0, now=1.0, decay=0.84, levels=np.zeros(8, dtype=np.float32))
    assert int(levels.argmax()) in (4, 5), f"тыловый тон должен пикать в задние секторы, max в секторе {int(levels.argmax())}"
