"""Reusable target scenarios kept separate from radar algorithms."""

from .models import Scenario, Target


def create_single_target_scenario(
    range_m: float = 30.0,
    radial_velocity_mps: float = 0.0,
    snr_db: float = 20.0,
    seed: int = 42,
) -> Scenario:
    """Return one configurable target for focused demonstrations."""
    return Scenario(
        name="Single target",
        targets=[Target("Target", range_m, radial_velocity_mps, 1.0)],
        snr_db=snr_db,
        random_seed=seed,
    )


def create_default_three_target_scenario(
    snr_db: float = 20.0, seed: int = 42
) -> Scenario:
    """Return the pedestrian, car, and wall scene from Stage 5."""
    return Scenario(
        name="Pedestrian, car, and wall",
        targets=[
            Target("Pedestrian", 12.0, 1.5, 0.4),
            Target("Car", 35.0, -8.0, 1.0),
            Target("Wall", 55.0, 0.0, 0.8),
        ],
        snr_db=snr_db,
        random_seed=seed,
    )


def create_snr_comparison_scenarios() -> list[Scenario]:
    """Return the default scene at four input-SNR levels."""
    return [
        create_default_three_target_scenario(snr_db=snr_db)
        for snr_db in (30.0, 20.0, 10.0, 0.0)
    ]


def create_resolution_demo_scenario() -> Scenario:
    """Return two equal targets separated by the theoretical 1 m resolution."""
    return Scenario(
        name="Range-resolution demonstration",
        targets=[
            Target("Target A", 30.0, 0.0, 1.0),
            Target("Target B", 31.0, 0.0, 1.0),
        ],
        snr_db=40.0,
        random_seed=42,
    )


def create_noise_only_scenario(snr_db: float = 20.0, seed: int = 42) -> Scenario:
    """Return an empty scene; relative SNR noise is zero without signal power."""
    return Scenario("Empty scene", [], snr_db, seed)
