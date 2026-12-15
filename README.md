**English** | [简体中文](README_CN.md)

# Hydromining ROS 2 Simulation System

[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-blue)](https://docs.ros.org/en/jazzy/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-orange)](https://gazebosim.org/docs/harmonic/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

An open-source autonomous hydromining robot simulation platform built on **ROS 2 Jazzy** and **Gazebo Harmonic**, designed for research and reproducible benchmarking in steep-seam hydraulic coal mining.

> **Current Status (`sim-v2.5`)**:
> - 237 unit tests passing; frozen physics checks and wide-task fidelity benchmarks pass.
> - Perception pipeline and rule-based decision baselines are fully reproducible.
> - **Honest note on Residual RL**: under `sim-v2.4`, residual RL matched or slightly improved over rules on homogeneous walls but underperformed on heterogeneous walls; under `sim-v2.5`, full RL training is still in progress. Please read [Known Issues](docs/已知问题-宽任务与残差RL-2026-11-13.md) before citing RL metrics.
> - Large raw artifacts (geometry caches, point cloud `.npz` dumps, replay buffers) are intentionally excluded from Git and can be regenerated via scripts.

---

## Simulation Demos

| Long-Band Autonomous Mining Replay | Whole-Wall Autonomous Mining Replay |
| :---: | :---: |
| ![Long-Band Hydromining Demo](assets/demos/hydromining_long_band_demo.gif) | ![Whole-Wall Hydromining Demo](assets/demos/hydromining_whole_wall_demo.gif) |

---

## Key Capabilities

- **Procedural Coal Wall Geometry**: Perlin-noise rough coal surfaces with configurable physical properties and roof/floor protection zones.
- **7-DOF Manipulator & Nozzle**: Franka Panda arm with high-pressure water-jet end effector (`src/hydromining_robot`).
- **Multi-Sensor Perception**: Simulated RGB-D camera and VLP-16 LiDAR with mist/dust observation degradation.
- **Physics-Based Jet Erosion**: Level-Set / heightfield erosion models with Marching Cubes mesh reconstruction.
- **Uncertainty-Aware Perception & Evaluation**: Surface reconstruction, uncertainty quantification, and standardized task metrics.
- **Planning & Control**: Next-Best-View (NBV) active sensing, programmatic scanning baselines, and standard Gymnasium-compatible RL interfaces.

---

## System Requirements

| Component | Version | Required |
| :--- | :--- | :---: |
| **Ubuntu** | 24.04 LTS | Yes (for ROS 2 + Gazebo) |
| **ROS 2** | Jazzy | Yes (for full Gazebo loop) |
| **Gazebo** | Harmonic (`gz-sim-8`) | Yes (for full Gazebo loop) |
| **Python** | 3.12+ | Yes |
| **RAM** | 16 GB+ (32 GB recommended) | Yes |
| **GPU** | Optional (recommended for Gazebo GUI / RL) | Optional |

---

## Quick Start

### 1. Automated Setup (Ubuntu 24.04 + ROS 2 Jazzy)

```bash
git clone https://github.com/tbxrelive/hydromining-ros2-sim.git
cd hydromining-ros2-sim
chmod +x scripts/setup_new_machine.sh
./scripts/setup_new_machine.sh
```

### 2. Activate Environment & Run a Closed-Loop Scenario

```bash
source setup_env.sh
python3 test_scripts/phase7_real_loop.py \
  --scenario tri_r5 \
  --max-steps 24 \
  --output results/phase7_try_$(date +%Y%m%d_%H%M%S)
```

For full manual installation steps, surrogate/headless benchmarks, and CUDA RL environment setup, see [QUICKSTART.md](QUICKSTART.md) and [README_CN.md](README_CN.md).

---

## Repository Structure

```text
hydromining-ros2-sim/
├── src/
│   ├── hydromining_robot/       # ROS 2 robot description (URDF/xacro), controllers, launch files
│   └── hydromining_sim/         # Gazebo Harmonic worlds, coal wall models, plugins
├── configs/                     # Versioned simulation & lock configurations (sim_v2.lock.json)
├── experiments/                 # Reproducible evaluation & benchmark harnesses
├── test_scripts/                # End-to-end closed-loop and surrogate test scripts
├── scripts/                     # Environment setup and batch reproduction scripts
├── assets/                      # Wall presets, previews, and demo GIFs
└── docs/                        # Phase documentation, technical notes, and known issues
```

---

## Contributing & Community

Contributions, bug reports, and benchmark extensions are welcome! Please read:
- [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow and PR guidelines
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards
- [SECURITY.md](SECURITY.md) for reporting vulnerabilities
- [CHANGELOG.md](CHANGELOG.md) for release history

---

## Citation

If you use this simulation platform in your research, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{hydromining_ros2_sim,
  author = {Star (tbxrelive)},
  title = {Hydromining ROS 2 Simulation System},
  year = {2026},
  url = {https://github.com/tbxrelive/hydromining-ros2-sim},
  license = {Apache-2.0}
}
```

---

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Star (`@tbxrelive`).
