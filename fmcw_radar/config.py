"""Radar configuration and derived FMCW quantities."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RadarConfig:
    """Validated FMCW radar parameters in SI units."""

    carrier_frequency_hz: float = 77e9
    bandwidth_hz: float = 150e6
    chirp_duration_s: float = 50e-6
    sampling_frequency_hz: float = 2.56e6
    num_chirps: int = 64
    chirp_repetition_interval_s: float | None = None
    speed_of_light_mps: float = 3e8

    def __post_init__(self) -> None:
        positive_fields = {
            "carrier_frequency_hz": self.carrier_frequency_hz,
            "bandwidth_hz": self.bandwidth_hz,
            "chirp_duration_s": self.chirp_duration_s,
            "sampling_frequency_hz": self.sampling_frequency_hz,
            "speed_of_light_mps": self.speed_of_light_mps,
        }
        for name, value in positive_fields.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite value greater than zero")
        if not isinstance(self.num_chirps, int) or self.num_chirps <= 0:
            raise ValueError("num_chirps must be a positive integer")
        if self.chirp_repetition_interval_s is not None:
            if (
                not math.isfinite(self.chirp_repetition_interval_s)
                or self.chirp_repetition_interval_s <= 0
            ):
                raise ValueError(
                    "chirp_repetition_interval_s must be greater than zero"
                )
        if self.samples_per_chirp < 2:
            raise ValueError("configuration must produce at least two samples per chirp")

    @property
    def chirp_repetition_interval(self) -> float:
        """Time between chirp starts; defaults to the chirp duration."""
        return (
            self.chirp_duration_s
            if self.chirp_repetition_interval_s is None
            else self.chirp_repetition_interval_s
        )

    @property
    def wavelength_m(self) -> float:
        return self.speed_of_light_mps / self.carrier_frequency_hz

    @property
    def chirp_slope_hz_per_s(self) -> float:
        return self.bandwidth_hz / self.chirp_duration_s

    @property
    def samples_per_chirp(self) -> int:
        return int(self.sampling_frequency_hz * self.chirp_duration_s)

    @property
    def range_resolution_m(self) -> float:
        return self.speed_of_light_mps / (2 * self.bandwidth_hz)

    @property
    def maximum_unambiguous_range_m(self) -> float:
        return (
            self.speed_of_light_mps
            * self.sampling_frequency_hz
            / (4 * self.chirp_slope_hz_per_s)
        )

    @property
    def velocity_resolution_mps(self) -> float:
        return self.wavelength_m / (
            2 * self.num_chirps * self.chirp_repetition_interval
        )

    @property
    def maximum_unambiguous_velocity_mps(self) -> float:
        return self.wavelength_m / (4 * self.chirp_repetition_interval)


def create_default_config() -> RadarConfig:
    """Return the radar configuration used throughout the learning stages."""
    return RadarConfig()
