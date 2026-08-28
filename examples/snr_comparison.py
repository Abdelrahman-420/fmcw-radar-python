"""Compare the default scene at four input-SNR values."""

import matplotlib.pyplot as plt

from fmcw_radar.config import create_default_config
from fmcw_radar.plotting import plot_snr_comparison
from fmcw_radar.processing import range_doppler_processing
from fmcw_radar.scenarios import create_snr_comparison_scenarios
from fmcw_radar.simulation import add_complex_gaussian_noise, simulate_scenario


config = create_default_config()
scenarios = create_snr_comparison_scenarios()
results = {}
for scenario in scenarios:
    clean = simulate_scenario(config, scenario)
    noisy = add_complex_gaussian_noise(clean, scenario.snr_db, scenario.random_seed)
    results[scenario.snr_db] = range_doppler_processing(noisy, config)

plot_snr_comparison(results, scenarios[0].targets)
plt.show()
