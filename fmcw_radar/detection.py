"""Fixed-threshold detection, CA-CFAR, and peak extraction."""

import numpy as np

from .models import Detection, DetectionMaskResult, RangeDopplerResult


def power_to_db(power: np.ndarray, reference_power: float | None = None) -> np.ndarray:
    """Convert linear power to dB safely, using the maximum by default."""
    if reference_power is None:
        reference_power = float(np.max(power)) if power.size else 0.0
    if reference_power <= 0:
        return np.full(power.shape, -np.inf)
    return 10 * np.log10(np.maximum(power / reference_power, 1e-24))


def fixed_threshold_detector(
    power_map: np.ndarray, threshold_db: float = -15.0
) -> DetectionMaskResult:
    """Detect cells above a global dB threshold relative to map maximum."""
    power_db = power_to_db(power_map)
    thresholds = np.full(power_map.shape, threshold_db, dtype=float)
    return DetectionMaskResult(thresholds, power_db > threshold_db)


def ca_cfar_1d(
    power_spectrum: np.ndarray,
    num_training_cells: int,
    num_guard_cells: int,
    alpha: float,
) -> DetectionMaskResult:
    """Apply manual Cell-Averaging CFAR to a one-dimensional power spectrum."""
    if power_spectrum.ndim != 1:
        raise ValueError("power_spectrum must be one-dimensional")
    if num_training_cells <= 0:
        raise ValueError("num_training_cells must be greater than zero")
    if num_guard_cells < 0:
        raise ValueError("num_guard_cells must be non-negative")
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero")

    thresholds = np.full(power_spectrum.shape, np.nan)
    detection_mask = np.zeros(power_spectrum.shape, dtype=bool)
    margin = num_training_cells + num_guard_cells

    for cut in range(margin, len(power_spectrum) - margin):
        left_training = power_spectrum[
            cut - margin:cut - num_guard_cells
        ]
        right_training = power_spectrum[
            cut + num_guard_cells + 1:cut + margin + 1
        ]
        training_cells = np.concatenate((left_training, right_training))

        # P_noise = (1/N) sum(P_i); guard cells and CUT are not included.
        local_noise_power = float(np.mean(training_cells))

        # T = alpha*P_noise. Alpha scales the threshold; it is not Pfa itself.
        thresholds[cut] = alpha * local_noise_power
        detection_mask[cut] = power_spectrum[cut] > thresholds[cut]

    return DetectionMaskResult(thresholds, detection_mask)


def ca_cfar_2d(
    power_map: np.ndarray,
    training_doppler_cells: int = 4,
    training_range_cells: int = 4,
    guard_doppler_cells: int = 1,
    guard_range_cells: int = 1,
    alpha: float = 8.0,
) -> DetectionMaskResult:
    """Apply understandable loop-based CA-CFAR to a 2D power map.

    The CUT is the current map cell. A surrounding training region estimates
    local noise; a central guard region prevents target leakage from biasing it.
    """
    if power_map.ndim != 2:
        raise ValueError("power_map must be two-dimensional")
    if training_doppler_cells <= 0 or training_range_cells <= 0:
        raise ValueError("training-cell counts must be greater than zero")
    if guard_doppler_cells < 0 or guard_range_cells < 0:
        raise ValueError("guard-cell counts must be non-negative")
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero")

    doppler_margin = training_doppler_cells + guard_doppler_cells
    range_margin = training_range_cells + guard_range_cells
    if (
        2 * doppler_margin + 1 > power_map.shape[0]
        or 2 * range_margin + 1 > power_map.shape[1]
    ):
        raise ValueError("CFAR training and guard regions are larger than the map")

    thresholds = np.full(power_map.shape, np.nan)
    detection_mask = np.zeros(power_map.shape, dtype=bool)
    outer_cell_count = (2 * doppler_margin + 1) * (2 * range_margin + 1)
    guard_cell_count = (2 * guard_doppler_cells + 1) * (
        2 * guard_range_cells + 1
    )
    training_cell_count = outer_cell_count - guard_cell_count

    for doppler_cut in range(
        doppler_margin, power_map.shape[0] - doppler_margin
    ):
        for range_cut in range(
            range_margin, power_map.shape[1] - range_margin
        ):
            outer = power_map[
                doppler_cut - doppler_margin:doppler_cut + doppler_margin + 1,
                range_cut - range_margin:range_cut + range_margin + 1,
            ]
            guard = power_map[
                doppler_cut - guard_doppler_cells:doppler_cut + guard_doppler_cells + 1,
                range_cut - guard_range_cells:range_cut + guard_range_cells + 1,
            ]
            training_power = float(np.sum(outer) - np.sum(guard))
            local_noise_power = training_power / training_cell_count
            threshold = alpha * local_noise_power
            thresholds[doppler_cut, range_cut] = threshold
            detection_mask[doppler_cut, range_cut] = (
                power_map[doppler_cut, range_cut] > threshold
            )

    return DetectionMaskResult(thresholds, detection_mask)


def extract_detections(
    result: RangeDopplerResult,
    detection_mask: np.ndarray,
    suppression_radius: int = 2,
) -> list[Detection]:
    """Use strongest-first non-maximum suppression to consolidate adjacent cells."""
    if detection_mask.shape != result.power_map.shape:
        raise ValueError("detection_mask shape must match the Range-Doppler map")
    if suppression_radius < 0:
        raise ValueError("suppression_radius must be non-negative")

    candidates = np.argwhere(detection_mask)
    if len(candidates) == 0:
        return []

    candidate_powers = result.power_map[detection_mask]
    strongest_first = np.argsort(candidate_powers)[::-1]
    suppressed = np.zeros(result.power_map.shape, dtype=bool)
    map_maximum = float(np.max(result.power_map))
    detections: list[Detection] = []

    for candidate_index in strongest_first:
        doppler_bin, range_bin = candidates[candidate_index]
        if suppressed[doppler_bin, range_bin]:
            continue

        strength_db = float(
            10 * np.log10(result.power_map[doppler_bin, range_bin] / map_maximum)
        )
        detections.append(
            Detection(
                range_m=float(result.range_axis_m[range_bin]),
                radial_velocity_mps=float(result.velocity_axis_mps[doppler_bin]),
                strength_db=strength_db,
                range_bin=int(range_bin),
                doppler_bin=int(doppler_bin),
            )
        )

        doppler_start = max(0, doppler_bin - suppression_radius)
        doppler_stop = min(
            result.power_map.shape[0], doppler_bin + suppression_radius + 1
        )
        range_start = max(0, range_bin - suppression_radius)
        range_stop = min(
            result.power_map.shape[1], range_bin + suppression_radius + 1
        )
        suppressed[doppler_start:doppler_stop, range_start:range_stop] = True

    return detections


def detect_targets(
    result: RangeDopplerResult,
    *,
    alpha: float = 8.0,
    training_doppler_cells: int = 4,
    training_range_cells: int = 4,
    guard_doppler_cells: int = 1,
    guard_range_cells: int = 1,
    suppression_radius: int = 2,
) -> tuple[list[Detection], DetectionMaskResult]:
    """Run 2D CA-CFAR followed by adjacent-peak consolidation."""
    cfar_result = ca_cfar_2d(
        result.power_map,
        training_doppler_cells,
        training_range_cells,
        guard_doppler_cells,
        guard_range_cells,
        alpha,
    )
    detections = extract_detections(
        result, cfar_result.detection_mask, suppression_radius
    )
    return detections, cfar_result
