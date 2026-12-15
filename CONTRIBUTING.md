# Contributing to Hydromining ROS 2 Simulation System

Thank you for your interest in contributing! This project aims to be a reproducible, extensible open-source research platform for autonomous hydraulic coal mining.

## How to Contribute

1. **Report bugs or request features**: Open an issue using the repository issue templates with environment details (Ubuntu, ROS 2, Gazebo, Python versions) and minimal reproduction steps.
2. **Submit code or documentation improvements**:
   - Fork the repository and create a topic branch from `main` (e.g., `feat/my-feature`, `fix/bug-description`, `docs/improve-quickstart`).
   - Keep commits focused and descriptive using Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `ci:`).
   - Do not commit virtual environments, large binary caches (`.npz`, replay buffers, trained weights), or local logs.
   - Add or update unit tests for new behavior and ensure `pytest` passes before opening a Pull Request.

## Scientific Integrity & Reproducibility

- Do not alter default physical simulation parameters without documenting the change and updating version lock files.
- Report both positive and negative experimental findings honestly with exact commands and seeds.

## Code of Conduct

All participants are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
