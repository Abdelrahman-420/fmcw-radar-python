"""Show two targets at the theoretical range-resolution spacing."""

import matplotlib.pyplot as plt

from fmcw_radar.config import create_default_config
from fmcw_radar.plotting import plot_range_profile
from fmcw_radar.processing import range_doppler_processing
from fmcw_radar.scenarios import create_resolution_demo_scenario
from fmcw_radar.simulation import simulate_scenario


config = create_default_config()
scenario = create_resolution_demo_scenario()
result = range_doppler_processing(simulate_scenario(config, scenario), config)
print(f"Theoretical range resolution: {config.range_resolution_m:.3f} m")
print("Window main-lobe overlap can still make exactly resolution-spaced peaks hard to separate.")
plot_range_profile(result, scenario.targets)
plt.show()
