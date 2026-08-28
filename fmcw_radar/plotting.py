"""Matplotlib visualization helpers kept separate from calculations."""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .detection import power_to_db
from .models import Detection, RangeDopplerResult, Target


def plot_range_profile(
    result: RangeDopplerResult,
    targets: Sequence[Target] = (),
    ax=None,
):
    """Plot maximum Range-Doppler power over velocity versus range."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    profile = np.max(result.power_map, axis=0)
    ax.plot(result.range_axis_m, power_to_db(profile))
    for target in targets:
        ax.axvline(target.range_m, linestyle="--", alpha=0.7, label=target.name)
    ax.set_title("Range Profile")
    ax.set_xlabel("Range [m]")
    ax.set_ylabel("Power [dB]")
    ax.grid(True)
    if targets:
        ax.legend()
    return ax


def plot_range_doppler(
    result: RangeDopplerResult,
    detections: Sequence[Detection] = (),
    targets: Sequence[Target] = (),
    ax=None,
    title: str = "Range-Doppler Map",
):
    """Plot a Range-Doppler power map with optional truth and detections."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5.5))
    image = ax.imshow(
        power_to_db(result.power_map),
        origin="lower",
        aspect="auto",
        extent=[
            result.range_axis_m[0],
            result.range_axis_m[-1],
            result.velocity_axis_mps[0],
            result.velocity_axis_mps[-1],
        ],
        vmin=-80,
        vmax=0,
        cmap="viridis",
    )
    if detections:
        ax.scatter(
            [d.range_m for d in detections],
            [d.radial_velocity_mps for d in detections],
            facecolors="none",
            edgecolors="red",
            s=80,
            label="Detections",
        )
    if targets:
        ax.scatter(
            [t.range_m for t in targets],
            [t.radial_velocity_mps for t in targets],
            color="white",
            marker="x",
            s=55,
            label="Ground truth",
        )
    ax.set_title(title)
    ax.set_xlabel("Range [m]")
    ax.set_ylabel("Radial Velocity [m/s]")
    if detections or targets:
        ax.legend()
    plt.colorbar(image, ax=ax, label="Power [dB]")
    return ax


def plot_cfar_result(
    range_axis_m: np.ndarray,
    power_profile: np.ndarray,
    thresholds: np.ndarray,
    detection_mask: np.ndarray,
    ax=None,
):
    """Plot a 1D power profile, adaptive CFAR threshold, and positive cells."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    reference = float(np.max(power_profile)) if power_profile.size else 0.0
    ax.plot(range_axis_m, power_to_db(power_profile, reference), label="Power")
    ax.plot(range_axis_m, power_to_db(thresholds, reference), label="CFAR threshold")
    ax.scatter(
        range_axis_m[detection_mask],
        power_to_db(power_profile, reference)[detection_mask],
        color="red",
        marker="x",
        label="Detected cells",
    )
    ax.set_title("1D CA-CFAR")
    ax.set_xlabel("Range [m]")
    ax.set_ylabel("Power [dB]")
    ax.grid(True)
    ax.legend()
    return ax


def plot_snr_comparison(
    results: Mapping[float, RangeDopplerResult],
    targets: Sequence[Target] = (),
):
    """Plot four Range-Doppler results using common educational formatting."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, (snr_db, result) in zip(axes.flat, results.items()):
        plot_range_doppler(
            result,
            targets=targets,
            ax=ax,
            title=f"Input SNR = {snr_db:.0f} dB",
        )
    figure.suptitle("Range-Doppler SNR Comparison")
    figure.tight_layout()
    return figure, axes
