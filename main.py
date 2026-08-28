"""Run the complete default FMCW radar workflow."""

import matplotlib.pyplot as plt

from fmcw_radar.config import create_default_config
from fmcw_radar.detection import detect_targets, fixed_threshold_detector
from fmcw_radar.plotting import plot_range_doppler
from fmcw_radar.processing import range_doppler_processing
from fmcw_radar.scenarios import create_default_three_target_scenario
from fmcw_radar.simulation import (
    add_complex_gaussian_noise,
    measured_snr_db,
    simulate_scenario,
)
from fmcw_radar.validation import validate_detections


def main(show_plots: bool = True) -> None:
    """Execute simulation, processing, detection, validation, and plotting."""
    config = create_default_config()
    scenario = create_default_three_target_scenario()

    clean_signal = simulate_scenario(config, scenario)
    noisy_signal = add_complex_gaussian_noise(
        clean_signal, scenario.snr_db, scenario.random_seed
    )
    rd_result = range_doppler_processing(noisy_signal, config)

    fixed_result = fixed_threshold_detector(rd_result.power_map, -15.0)
    detections, cfar_result = detect_targets(rd_result, alpha=8.0)
    validation = validate_detections(detections, scenario.targets, rd_result)

    print("=== Default FMCW radar scene ===")
    print(f"Signal shape:              {clean_signal.shape}")
    print(f"Requested input SNR:       {scenario.snr_db:.2f} dB")
    print(f"Measured input SNR:        {measured_snr_db(clean_signal, noisy_signal):.2f} dB")
    print(f"Range-bin spacing:         {rd_result.range_bin_spacing_m:.3f} m")
    print(f"Velocity-bin spacing:      {rd_result.velocity_bin_spacing_mps:.3f} m/s")
    print(f"Fixed-threshold cells:     {fixed_result.detection_mask.sum()}")
    print(f"CA-CFAR-positive cells:    {cfar_result.detection_mask.sum()}")
    print(f"Consolidated detections:   {len(detections)}")
    print(f"\n{validation}")

    if show_plots:
        plot_range_doppler(
            rd_result,
            detections=detections,
            targets=scenario.targets,
            title="Default Three-Target Scene with CA-CFAR Detections",
        )
        plt.show()


if __name__ == "__main__":
    main()
