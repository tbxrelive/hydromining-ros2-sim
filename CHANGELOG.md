# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Internationalized English `README.md` alongside preserved Chinese `README_CN.md` with simulation replay demo GIFs.
- Open-source governance files: Apache-2.0 `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, and GitHub issue/PR templates.
- `sim-v2.5` wide-task physical consistency options (`kernel.max_distance`, `elementwise_standoff`, `rule_duration_from_kernel`, `env.repel_radius`) and known-issues documentation.
- E3-v2.1 perception calibration, three-way classification verification, and 237 passing unit tests.

### Fixed
- Residual wrapper observation shape mismatch on shielded step termination.
- Scenario and mesh index propagation in evaluation `reset()`.
- Wide-task heightfield coverage NaN at upper boundary.
- Removed accidentally tracked virtual environment and large raw artifacts from version control.

## [0.1.0] - 2026-10-26

### Added
- Initial public release of the ROS 2 Jazzy + Gazebo Harmonic hydromining robot simulation system (Phases 1–7).
- Procedural rough coal wall generation, 7-DOF Franka Panda + water-jet nozzle model, RGB-D & VLP-16 LiDAR perception, Level-Set erosion, and rule-based closed-loop baseline.
