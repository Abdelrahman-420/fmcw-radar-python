"""Small data models shared by the FMCW radar modules."""

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass(frozen=True)
class Target:
    """A point target with relative, uncalibrated echo strength."""

    name: str
    range_m: float
    radial_velocity_mps: float
    reflectivity: float = 1.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("target name must not be empty")
        if not math.isfinite(self.range_m) or self.range_m < 0:
            raise ValueError("target range_m must be finite and non-negative")
        if not math.isfinite(self.radial_velocity_mps):
            raise ValueError("target radial_velocity_mps must be finite")
        if not math.isfinite(self.reflectivity) or self.reflectivity <= 0:
            raise ValueError("target reflectivity must be finite and greater than zero")


@dataclass(frozen=True)
class Scenario:
    """Targets and reproducible input-noise settings for one simulation."""

    name: str
    targets: list[Target] = field(default_factory=list)
    snr_db: float = 20.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("scenario name must not be empty")
        if not math.isfinite(self.snr_db):
            raise ValueError("scenario snr_db must be finite")
        if not isinstance(self.random_seed, int):
            raise ValueError("scenario random_seed must be an integer")


@dataclass(frozen=True)
class RangeProcessingResult:
    """Positive-frequency Range FFT output and its physical axis."""

    complex_spectrum: np.ndarray
    range_axis_m: np.ndarray

    @property
    def power_profile(self) -> np.ndarray:
        if self.complex_spectrum.size == 0:
            return np.zeros_like(self.range_axis_m)
        return np.max(np.abs(self.complex_spectrum) ** 2, axis=0)


@dataclass(frozen=True)
class RangeDopplerResult:
    """Processed Range-Doppler data and physical axes."""

    complex_map: np.ndarray
    magnitude_map: np.ndarray
    power_map: np.ndarray
    range_axis_m: np.ndarray
    velocity_axis_mps: np.ndarray

    @property
    def range_bin_spacing_m(self) -> float:
        return float(self.range_axis_m[1] - self.range_axis_m[0])

    @property
    def velocity_bin_spacing_mps(self) -> float:
        return float(self.velocity_axis_mps[1] - self.velocity_axis_mps[0])


@dataclass(frozen=True)
class Detection:
    """One consolidated target-like peak in the Range-Doppler map."""

    range_m: float
    radial_velocity_mps: float
    strength_db: float
    range_bin: int
    doppler_bin: int


@dataclass(frozen=True)
class DetectionMaskResult:
    """Threshold values and the cells that exceeded them."""

    thresholds: np.ndarray
    detection_mask: np.ndarray


@dataclass(frozen=True)
class TargetMatch:
    """Ground-truth target and its optional matched detection."""

    target: Target
    detection: Detection | None
    range_error_m: float | None
    velocity_error_mps: float | None

    @property
    def detected(self) -> bool:
        return self.detection is not None


@dataclass(frozen=True)
class ValidationSummary:
    """Matching results and aggregate target-detection counts."""

    matches: list[TargetMatch]
    false_alarms: list[Detection]

    @property
    def correct_detections(self) -> int:
        return sum(match.detected for match in self.matches)

    @property
    def missed_targets(self) -> int:
        return sum(not match.detected for match in self.matches)

    def __str__(self) -> str:
        lines = [
            "Target       True R  Est. R  R error  True v   Est. v  v error  Result",
            "-" * 78,
        ]
        for match in self.matches:
            target = match.target
            if match.detection is None:
                lines.append(
                    f"{target.name:<12}{target.range_m:7.2f}      --       --"
                    f" {target.radial_velocity_mps:+7.2f}       --       --  MISSED"
                )
            else:
                detection = match.detection
                lines.append(
                    f"{target.name:<12}{target.range_m:7.2f}"
                    f" {detection.range_m:7.2f} {match.range_error_m:+8.2f}"
                    f" {target.radial_velocity_mps:+7.2f}"
                    f" {detection.radial_velocity_mps:+8.2f}"
                    f" {match.velocity_error_mps:+8.2f}  DETECTED"
                )
        lines.append(
            f"Correct: {self.correct_detections}, Missed: {self.missed_targets}, "
            f"False alarms: {len(self.false_alarms)}"
        )
        return "\n".join(lines)
