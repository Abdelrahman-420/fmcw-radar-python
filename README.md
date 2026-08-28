# FMCW Radar Scene Simulation and Range-Doppler Processing in Python

## Overview

This project is an educational/reference FMCW radar simulator. It demonstrates
how complex-baseband samples become range and radial-velocity estimates and how
automatic detection can be performed with fixed thresholds and CA-CFAR.

This is not a complete automotive radar simulator.

## Features

- Multiple stationary and moving targets
- Complex-baseband FMCW simulation and relative target strengths
- Reproducible complex Gaussian noise with configurable SNR
- Hann-windowed Range FFT and Doppler FFT
- Range-Doppler maps
- Fixed-threshold and manual CA-CFAR detection
- Peak consolidation and ground-truth validation
- Reusable scenarios and examples

## Installation and use

```bash
python -m venv .venv
python -m pip install -e .
python main.py
```

Run an example after installing the package:

```bash
python examples/single_target.py
python examples/cfar_demo.py
```

## Processing pipeline

```text
Radar configuration
↓
Scenario and target superposition
↓
Complex Gaussian noise
↓
Hann window and Range FFT
↓
Hann window and Doppler FFT
↓
Range-Doppler power map
↓
Fixed threshold or CA-CFAR
↓
Peak consolidation
↓
Ground-truth validation
```

## Important equations

The chirp slope is `S = B/Tc`. A target at range `R` creates range beat
frequency `fr = 2SR/c`, which converts back with `R = cfr/(2S)`.

Wavelength is `lambda = c/fc`. Radial velocity creates Doppler frequency
`fD = 2v/lambda`, which converts with `v = lambda*fD/2`.

The theoretical range resolution is `delta_R = c/(2B)`. Approximate limits are
`Rmax = c*fs/(4S)` and `vmax = lambda/(4Tr)`.

## Sign convention

Negative radial velocity means approaching; positive radial velocity means
moving away. The baseband phase sign and Doppler FFT axis are paired to preserve
this convention.

## Limitations

The project does not model antenna arrays, angle estimation, azimuth/elevation,
MIMO, 3D localization, multipath, ray tracing, hardware impairments, phase noise,
ADC quantization, tracking, classification, micro-Doppler, or a calibrated radar
equation. Target strength is a simplified relative-strength model.

Targets near FFT resolution can merge after windowing. Targets outside the
unambiguous range or velocity limits alias and are rejected by the simulator.
CFAR edge cells are not tested when a complete training region cannot fit.

## Future work

Possible extensions include antenna-array and angle-of-arrival simulation, MIMO,
a range-Doppler-angle cube, multipath and realistic propagation, tracking,
classification, larger scenario generation, and GPU acceleration.
