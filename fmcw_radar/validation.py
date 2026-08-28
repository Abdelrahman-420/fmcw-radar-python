"""Ground-truth matching for simulated radar detections."""

from .models import Detection, RangeDopplerResult, Target, TargetMatch, ValidationSummary


def validate_detections(
    detections: list[Detection],
    targets: list[Target],
    result: RangeDopplerResult,
    range_tolerance_m: float | None = None,
    velocity_tolerance_mps: float | None = None,
) -> ValidationSummary:
    """Greedily match detections to truth using physically meaningful tolerances."""
    if range_tolerance_m is None:
        range_tolerance_m = result.range_bin_spacing_m / 2 + 1e-12
    if velocity_tolerance_mps is None:
        velocity_tolerance_mps = result.velocity_bin_spacing_mps / 2 + 1e-12
    if range_tolerance_m < 0 or velocity_tolerance_mps < 0:
        raise ValueError("validation tolerances must be non-negative")

    unmatched = set(range(len(detections)))
    matches: list[TargetMatch] = []

    for target in targets:
        candidates: list[tuple[float, int, float, float]] = []
        for detection_index in unmatched:
            detection = detections[detection_index]

            # Signed errors: e_R=R_est-R_true and e_v=v_est-v_true.
            range_error = detection.range_m - target.range_m
            velocity_error = (
                detection.radial_velocity_mps - target.radial_velocity_mps
            )
            if (
                abs(range_error) <= range_tolerance_m
                and abs(velocity_error) <= velocity_tolerance_mps
            ):
                normalized_distance = (
                    abs(range_error) / max(range_tolerance_m, 1e-15)
                    + abs(velocity_error) / max(velocity_tolerance_mps, 1e-15)
                )
                candidates.append(
                    (normalized_distance, detection_index, range_error, velocity_error)
                )

        if not candidates:
            matches.append(TargetMatch(target, None, None, None))
            continue

        _, best_index, range_error, velocity_error = min(candidates)
        unmatched.remove(best_index)
        matches.append(
            TargetMatch(
                target,
                detections[best_index],
                range_error,
                velocity_error,
            )
        )

    false_alarms = [detections[index] for index in sorted(unmatched)]
    return ValidationSummary(matches, false_alarms)
