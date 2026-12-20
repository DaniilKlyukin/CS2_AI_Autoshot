from typing import Dict
import numpy as np


SURROUND_51_ANGLES: Dict[int, float] = {
    0: -45.0,
    1: 45.0,
    2: 0.0,
    4: -135.0,
    5: 135.0,
}

SURROUND_71_ANGLES: Dict[int, float] = {
    0: -45.0,
    1: 45.0,
    2: 0.0,
    4: -150.0,
    5: 150.0,
    6: -90.0,
    7: 90.0,
}


def level_to_color(t: float) -> str:
    t = max(0.0, min(1.0, t))
    if t <= 0.02:
        return "#181d27"

    if t < 0.45:
        k = t / 0.45
        r = int(24 + (255 - 24) * k)
        g = int(40 + (208 - 40) * k)
        b = int(58 + (0 - 58) * k)
    else:
        k = (t - 0.45) / 0.55
        r = 255
        g = int(208 + (46 - 208) * k)
        b = int(0 + (31 - 0) * k)

    return f"#{r:02x}{g:02x}{b:02x}"


def resolve_shape(shape_mode: str, has_real_surround_now: bool, last_surround_time: float, now: float) -> str:
    if shape_mode in ("circle", "semicircle"):
        return shape_mode

    if has_real_surround_now:
        return "circle"
    if last_surround_time > 0 and (now - last_surround_time) < 3.0:
        return "circle"
    return "semicircle"


def project_angles_to_sectors(
    angles_deg: np.ndarray,
    bin_rms: np.ndarray,
    num_sectors: int,
    shape: str,
) -> np.ndarray:
    if shape == "semicircle":
        folded = np.where(
            np.abs(angles_deg) > 90.0,
            np.sign(angles_deg) * (180.0 - np.abs(angles_deg)),
            angles_deg,
        )
        step = 180.0 / num_sectors
        sector_centers = -90.0 + (np.arange(num_sectors, dtype=np.float32) + 0.5) * step
        diff = sector_centers[:, None] - folded[None, :]
        sigma = max(10.0, 90.0 / num_sectors)
    else:
        sector_centers = np.arange(num_sectors, dtype=np.float32) * (360.0 / num_sectors)
        diff = (sector_centers[:, None] - angles_deg[None, :] + 180.0) % 360.0 - 180.0
        sigma = max(15.0, 160.0 / num_sectors)

    weights = np.exp(-0.5 * (diff / sigma) ** 2)
    weights[np.abs(diff) > (sigma * 2.2)] = 0.0
    return np.sqrt(np.sum((bin_rms[None, :] ** 2) * weights, axis=1)).astype(np.float32)


def compute_sector_energies(
    samples: np.ndarray,
    channels: int,
    sample_rate: int,
    num_sectors: int,
    noise_floor: float,
    sensitivity: float,
    shape_mode: str,
    last_surround_time: float,
    now: float,
    last_lmb_time: float,
    own_shot_mute_ms: float,
    ignore_own_shots: bool,
    decay: float,
    levels: np.ndarray,
) -> tuple[np.ndarray, str, float]:
    """Pure DSP math: returns (new_levels, shape, last_surround_time)."""
    ch_rms_all = np.sqrt(np.mean(samples ** 2, axis=0))
    front_rms = float(np.sqrt(np.mean(ch_rms_all[:2] ** 2)))
    rear_rms = float(np.sqrt(np.mean(ch_rms_all[4:] ** 2))) if channels >= 6 else 0.0
    has_real_surround = (channels >= 6) and (rear_rms > max(1e-4, 0.05 * front_rms))

    shape = resolve_shape(shape_mode, has_real_surround, last_surround_time, now)

    rms_total = float(np.sqrt(np.mean(samples ** 2)))
    if rms_total <= noise_floor:
        return np.zeros(num_sectors, dtype=np.float32), shape, last_surround_time

    n = len(samples)
    win = np.hanning(n)[:, None]
    spec = np.fft.rfft(samples * win, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / max(8000, sample_rate))

    band = (freqs >= 150.0) & (freqs <= 6500.0)
    if not np.any(band):
        return np.zeros(num_sectors, dtype=np.float32), shape, last_surround_time

    if has_real_surround:
        ch_map = SURROUND_71_ANGLES if channels >= 8 else SURROUND_51_ANGLES
        ch_indices = [idx for idx in ch_map.keys() if idx < channels]
        ch_rad = np.deg2rad([ch_map[idx] for idx in ch_indices])

        mags = np.abs(spec[band][:, ch_indices])
        power = np.sum(mags ** 2, axis=1)
        total_power = float(np.sum(power)) + 1e-12
        bin_rms = rms_total * np.sqrt(power / total_power)

        vx = np.sum(mags * np.sin(ch_rad)[None, :], axis=1)
        vy = np.sum(mags * np.cos(ch_rad)[None, :], axis=1)
        angles_deg = np.rad2deg(np.arctan2(vx, vy))
        energies = project_angles_to_sectors(angles_deg, bin_rms, num_sectors, shape)
    else:
        mag_l = np.abs(spec[band, 0])
        mag_r = np.abs(spec[band, 1]) if channels >= 2 else mag_l

        power = 0.5 * (mag_l ** 2 + mag_r ** 2)
        total_power = float(np.sum(power)) + 1e-12
        bin_rms = rms_total * np.sqrt(power / total_power)

        pan = (mag_r - mag_l) / (mag_r + mag_l + 1e-8)
        angles_deg = pan * 90.0
        energies = project_angles_to_sectors(angles_deg, bin_rms, num_sectors, shape)

    eff = np.maximum(0.0, energies - noise_floor)
    instant_levels = np.clip((eff * sensitivity * 4.5) ** 0.52, 0.0, 1.0)

    if len(levels) != num_sectors:
        levels = np.zeros(num_sectors, dtype=np.float32)
    new_levels = np.maximum(instant_levels, levels * decay)

    return new_levels, shape, last_surround_time
