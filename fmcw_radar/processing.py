"""Windowed Range FFT and Range-Doppler processing."""

import numpy as np

from .config import RadarConfig
from .models import RangeDopplerResult, RangeProcessingResult


def _validate_signal_shape(signal: np.ndarray, config: RadarConfig) -> None:
    expected = (config.num_chirps, config.samples_per_chirp)
    if signal.shape != expected:
        raise ValueError(f"signal shape must be {expected}, received {signal.shape}")


def range_processing(
    signal: np.ndarray, config: RadarConfig
) -> RangeProcessingResult:
    """Apply a Hann window and Range FFT along fast-time axis 1."""
    _validate_signal_shape(signal, config)
    fast_time_window = np.hanning(config.samples_per_chirp)[np.newaxis, :]
    full_spectrum = np.fft.fft(signal * fast_time_window, axis=1)
    frequencies_hz = np.fft.fftfreq(
        config.samples_per_chirp, d=1 / config.sampling_frequency_hz
    )
    positive_mask = frequencies_hz >= 0
    positive_frequencies_hz = frequencies_hz[positive_mask]

    # R = c*fr/(2*S): convert each positive beat-frequency bin to metres.
    range_axis_m = (
        config.speed_of_light_mps
        * positive_frequencies_hz
        / (2 * config.chirp_slope_hz_per_s)
    )
    return RangeProcessingResult(full_spectrum[:, positive_mask], range_axis_m)


def range_doppler_processing(
    signal: np.ndarray, config: RadarConfig
) -> RangeDopplerResult:
    """Apply Range FFT on axis 1 and Doppler FFT on slow-time axis 0."""
    range_result = range_processing(signal, config)
    slow_time_window = np.hanning(config.num_chirps)[:, np.newaxis]
    doppler_spectrum = np.fft.fft(
        range_result.complex_spectrum * slow_time_window, axis=0
    )
    complex_map = np.fft.fftshift(doppler_spectrum, axes=0)
    doppler_frequencies_hz = np.fft.fftshift(
        np.fft.fftfreq(config.num_chirps, d=config.chirp_repetition_interval)
    )

    # vr = lambda*fD/2: convert shifted Doppler-frequency bins to signed speed.
    velocity_axis_mps = config.wavelength_m * doppler_frequencies_hz / 2
    magnitude_map = np.abs(complex_map)
    power_map = magnitude_map**2
    return RangeDopplerResult(
        complex_map=complex_map,
        magnitude_map=magnitude_map,
        power_map=power_map,
        range_axis_m=range_result.range_axis_m,
        velocity_axis_mps=velocity_axis_mps,
    )
