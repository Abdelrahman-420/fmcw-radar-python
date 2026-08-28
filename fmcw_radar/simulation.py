"""Complex-baseband FMCW target and noise simulation."""

import numpy as np

from .config import RadarConfig
from .models import Scenario, Target


def _validate_target_is_unambiguous(config: RadarConfig, target: Target) -> None:
    if target.range_m >= config.maximum_unambiguous_range_m:
        raise ValueError(
            f"target {target.name!r} range must be below the unambiguous limit "
            f"of {config.maximum_unambiguous_range_m:.3f} m"
        )
    if abs(target.radial_velocity_mps) >= config.maximum_unambiguous_velocity_mps:
        raise ValueError(
            f"target {target.name!r} speed magnitude must be below the "
            f"unambiguous limit of {config.maximum_unambiguous_velocity_mps:.3f} m/s"
        )


def simulate_scenario(config: RadarConfig, scenario: Scenario) -> np.ndarray:
    """Return shape ``(num_chirps, samples_per_chirp)`` complex radar data.

    Columns are fast time (range); rows are slow time (Doppler). Reflectivity is
    used directly as relative amplitude to preserve Stage 5 behavior. It is not
    a calibrated radar-equation received power.
    """
    fast_time_s = np.arange(config.samples_per_chirp) / config.sampling_frequency_hz
    slow_time_s = np.arange(config.num_chirps) * config.chirp_repetition_interval
    signal = np.zeros(
        (config.num_chirps, config.samples_per_chirp), dtype=np.complex128
    )

    for target in scenario.targets:
        _validate_target_is_unambiguous(config, target)

        # fr = 2*S*R/c: phase progression across columns carries range.
        range_frequency_hz = (
            2 * config.chirp_slope_hz_per_s * target.range_m
            / config.speed_of_light_mps
        )

        # fD = 2*v/lambda: phase progression across rows carries radial velocity.
        doppler_frequency_hz = (
            2 * target.radial_velocity_mps / config.wavelength_m
        )

        range_phase = range_frequency_hz * fast_time_s[np.newaxis, :]
        doppler_phase = doppler_frequency_hz * slow_time_s[:, np.newaxis]

        # The positive Doppler phase sign is paired with the standard FFT axis so
        # positive velocity means moving away, preserving the Stage 5 convention.
        signal += target.reflectivity * np.exp(
            1j * 2 * np.pi * (range_phase + doppler_phase)
        )

    return signal


def add_complex_gaussian_noise(
    signal: np.ndarray, snr_db: float, seed: int
) -> np.ndarray:
    """Add reproducible complex Gaussian noise at the requested average SNR.

    For an empty/zero-valued scene, relative SNR is undefined; a copy of the
    zero signal is returned so empty-scenario processing remains deterministic.
    """
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    signal_power = float(np.mean(np.abs(signal) ** 2))
    if signal_power == 0.0:
        return signal.copy()

    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    component_std = np.sqrt(noise_power / 2)
    rng = np.random.default_rng(seed)
    noise = component_std * (
        rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
    )
    return signal + noise


def measured_snr_db(clean_signal: np.ndarray, noisy_signal: np.ndarray) -> float:
    """Measure SNR from clean data and the noise inferred by subtraction."""
    signal_power = float(np.mean(np.abs(clean_signal) ** 2))
    noise_power = float(np.mean(np.abs(noisy_signal - clean_signal) ** 2))
    if signal_power == 0.0 and noise_power == 0.0:
        return float("nan")
    if noise_power == 0.0:
        return float("inf")
    return float(10 * np.log10(signal_power / noise_power))
