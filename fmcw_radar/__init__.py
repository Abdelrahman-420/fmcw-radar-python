"""Educational FMCW radar scene simulation and processing package."""

from .config import RadarConfig, create_default_config
from .models import Detection, RangeDopplerResult, Scenario, Target
from .processing import range_doppler_processing, range_processing
from .scenarios import create_default_three_target_scenario
from .simulation import add_complex_gaussian_noise, simulate_scenario

__all__ = [
    "Detection",
    "RadarConfig",
    "RangeDopplerResult",
    "Scenario",
    "Target",
    "add_complex_gaussian_noise",
    "create_default_config",
    "create_default_three_target_scenario",
    "range_doppler_processing",
    "range_processing",
    "simulate_scenario",
]
