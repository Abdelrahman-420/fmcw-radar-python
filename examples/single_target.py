"""Estimate one stationary target's range and velocity."""

import matplotlib.pyplot as plt

from fmcw_radar.config import create_default_config
from fmcw_radar.plotting import plot_range_doppler
from fmcw_radar.processing import range_doppler_processing
from fmcw_radar.scenarios import create_single_target_scenario
from fmcw_radar.simulation import simulate_scenario


config = create_default_config()
scenario = create_single_target_scenario(30.0, 0.0)
result = range_doppler_processing(simulate_scenario(config, scenario), config)

doppler_bin, range_bin = divmod(result.power_map.argmax(), result.power_map.shape[1])
print(f"Estimated range: {result.range_axis_m[range_bin]:.3f} m")
print(f"Estimated velocity: {result.velocity_axis_mps[doppler_bin]:+.3f} m/s")
plot_range_doppler(result, targets=scenario.targets, title=scenario.name)
plt.show()
