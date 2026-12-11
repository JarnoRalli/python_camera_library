[![pre-commit](https://github.com/JarnoRalli/python_camera_library/actions/workflows/pre-commit.yml/badge.svg?event=push)](https://github.com/JarnoRalli/python_camera_library/actions/workflows/pre-commit.yml)
[![Tests](https://github.com/JarnoRalli/python_camera_library/actions/workflows/test.yml/badge.svg?branch=main&event=push)](https://github.com/JarnoRalli/python_camera_library/actions/workflows/test.yml)

# Python Camera Library

This repository demonstrates how several camera models operate, including rectilinear (pinhole), omnidirectional, and fisheye models. The rectilinear camera module provides functions such as forward- and back-projection, while the omnidirectional camera module generates lookup tables (LUTs) for interpolating and converting omnidirectional images into rectilinear ones. Here, forward projection refers to mapping 3D real-world points onto the 2D image plane through a pinhole camera model, while back-projection refers to the inverse, mapping 2D image-plane points back into 3D space.

---

## 1. Key Features

- **Rectilinear Camera**: Forward/backward projections, depth maps to 3D point clouds.
- **Fisheye Cameras**: Equidistant and equisolid models and mappings.
- **Omnidirectional Camera**: Omnidirectional to perspective look-up-table generation and remapping.
- **Homography**: DLT (Direct Linear Transformation) homography calculation, rotation/translation extraction, and scale estimation.
- **Stereo & KITTI Integration**: Utilities for working with stereo depth maps and KITTI dataset coordinate transformations.

---

## 2. Directories

* [conda](./conda/README.md)
  * This directory contains a YAML file for generating a Conda environment that can be used to execute the examples.
* [documentation](./documentation/README.md)
  * This directory contains explanations and documentation related to different camera models.
* [examples](./examples/README.md)
  * This directory contains sample code.
* [test_data](./test_data/README.md)
  * This directory contains test data used in the examples.
* [tests](./tests)
  * This directory contains tests for the Python library.
* [src](./src)
  * This directory contains the camera library code.

---

## 3. Installation

Requires **Python 3.13 or newer**. Install the package in editable mode:

```bash
pip install -e .
```

For development, testing, and linting tools:

```bash
pip install -e ".[dev]"
```

---

## 4. Running Tests, Linting & Type Checking

With the package installed in editable mode (`pip install -e ".[dev]"`), `pyproject.toml` configures paths and tool settings automatically.

Run unit tests with `pytest`:

```bash
pytest -v
```

Run static type checking with `mypy`:

```bash
mypy
```

Run formatting, linting (`ruff`), type checking (`mypy`), and NumPy docstring validation (`numpydoc`) across all files via `pre-commit`:

```bash
pre-commit run --all-files
```

---

## 5. Examples

Example scripts are available in the [`examples/`](examples/) directory:

- **Homography:** `python examples/homography_example.py`
- **Fisheye / Omnidirectional:** `python examples/omnidirectional_example.py`
- **Stereo Camera & Open3D Point Cloud Export:** `python examples/stereo_camera_example.py`
- **KITTI Dataset LiDAR & Camera Projection:** `python examples/kitti_example.py`

---

## 6. Documentation

Check out the Jupyter notebooks in the [`documentation/`](documentation/) directory for in-depth mathematical derivations and visual explanations:
- `documentation/pinhole_projection.ipynb`
- `documentation/fisheye_camera_models.ipynb`
- `documentation/camera_pose_to_homography.ipynb`
- `documentation/visualize_coordinate_systems.ipynb`

---

## 7. License

Distributed under the **BSD 3-Clause License**. See [`LICENSE`](LICENSE) for more details.
