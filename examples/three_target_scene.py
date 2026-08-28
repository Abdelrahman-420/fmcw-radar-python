"""Run CA-CFAR on the default moving three-target scene."""

import matplotlib.pyplot as plt

from fmcw_radar.config import create_default_config
from fmcw_radar.detection import detect_targets
from fmcw_radar.plotting import plot_range_doppler
from fmcw_radar.processing import range_doppler_processing
from fmcw_radar.scenarios import create_default_three_target_scenario
from fmcw_radar.simulation import add_complex_gaussian_noise, simulate_scenario
from fmcw_radar.validation import validate_detections


config = create_default_config()
scenario = create_default_three_target_scenario()
clean = simulate_scenario(config, scenario)
noisy = add_complex_gaussian_noise(clean, scenario.snr_db, scenario.random_seed)
result = range_doppler_processing(noisy, config)
detections, _ = detect_targets(result)
print(validate_detections(detections, scenario.targets, result))
plot_range_doppler(result, detections, scenario.targets, title=scenario.name)
plt.show()
