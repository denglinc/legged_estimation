# Installation

`legged_estimation` builds as a `Python 3.12` package with a compiled `C++17` `nanobind` Gauss–Newton extension (`_gn`), optional `JAX` (`float64`) modules for noise covariance calibration, and `C++17` / ROS 2 Jazzy packages under `deploy/`.

## 1. Clone Repository and Pull Git LFS Datasets

Both `datasets/b1/` (Unitree B1 quadruped, 216 s at 200 Hz) and the 33 non-fallen OptiTrack trajectories in `datasets/g1_*/` (Unitree G1 29-DoF humanoid, 500 Hz), together with robot meshes, are stored via Git LFS:

```bash
git clone https://github.com/denglinc/legged_estimation.git
cd legged_estimation
git lfs install --local && git lfs pull
```

Raw BeyondMimic ROS 2 bags and additional takes from `Dataset_beyondmimic.zip` can also be imported locally after environment setup via `scripts/import_takes.py`:

```bash
python scripts/import_takes.py --archive /path/to/Dataset_beyondmimic.zip --jobs 4
```

## 2. Create the Conda or Mamba Environment

`pinocchio` (including `pinocchio.casadi`) and `casadi` are installed from `conda-forge` via `environment.yml`:

```bash
mamba env create -f environment.yml
conda activate legged
```

## 3. Build the Python Package and C++17 Extension

```bash
pip install --no-build-isolation --no-deps -e .
```

:::{note}
By default, CMake compiles the `C++17` Gauss–Newton kernel (`cpp/`) with `-march=native` for the host CPU. For portable binaries or `aarch64` cross-compilation, disable native architecture flags:

```bash
CMAKE_ARGS="-DLEGGED_NATIVE_ARCH=OFF" pip install --no-build-isolation --no-deps -e .
```
:::

## 4. Optional Components

### 4.1 JAX Calibration (`CPU float64`)

Required for `scripts/train.py` and `tests/differentiable/`:

```bash
pip install --no-deps jax==0.12.0.1 jaxlib==0.12.0.1 ml_dtypes==0.6.0 opt_einsum==3.4.0
```

### 4.2 Standalone C++17 Gauss–Newton Kernel (`cpp/`)

Builds `cpp/` as an `Eigen`-only static library (`legged_gn`) without Python dependencies:

```bash
cmake -S . -B build/robot -DLEGGED_BUILD_PYTHON=OFF -DLEGGED_NATIVE_ARCH=OFF
cmake --build build/robot -j
cmake --install build/robot --prefix <prefix>
```

### 4.3 Standalone C++17 Online Library (`deploy/online_core/`)

Builds `deploy/online_core/` (requires `Eigen >= 3.4`, `Pinocchio >= 3`, and `yaml-cpp`, without ROS):

```bash
cmake -S deploy/online_core -B build/online -DCMAKE_BUILD_TYPE=Release
cmake --build build/online -j
ctest --test-dir build/online --output-on-failure
```

### 4.4 Documentation Site

Builds this documentation locally with Sphinx and `sphinx_rtd_theme`:

```bash
pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## 5. Run Verification Tests

`scripts/check.py` runs each native solver backend in an isolated OS process so `libblasfeo` symbols from `CasADi`/`Fatrop` and `acados` are not loaded into the same address space:

```bash
# Fast core unit tests and C++17 GN kernel tests
python scripts/check.py --only core,gn

# Include Fatrop and JAX differentiable twin tests
python scripts/check.py --only core,gn,fatrop,jax
```
