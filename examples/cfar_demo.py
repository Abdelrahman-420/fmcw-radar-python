"""Demonstrate one-dimensional CA-CFAR on a small known power profile."""

import matplotlib.pyplot as plt
import numpy as np

from fmcw_radar.detection import ca_cfar_1d
from fmcw_radar.plotting import plot_cfar_result


power = np.ones(31)
power[15] = 20.0
result = ca_cfar_1d(power, num_training_cells=5, num_guard_cells=1, alpha=4.0)
print(f"Strong CUT detected: {result.detection_mask[15]}")
plot_cfar_result(
    np.arange(len(power), dtype=float),
    power,
    result.thresholds,
    result.detection_mask,
)
plt.show()
