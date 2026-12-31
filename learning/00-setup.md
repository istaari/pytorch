# Setup and Local Workflow

This guide shows how to build, test, and lint PyTorch from source using `scikit-build-core` and `spin`. Choose the full source build for C++ changes, or the nightly workflow for Python-only edits.

## Prerequisites

Install these tools before building from source. Versions match [pyproject.toml](../pyproject.toml), [CMakeLists.txt](../CMakeLists.txt), [README.md](../README.md), and [requirements-build.txt](../requirements-build.txt).

| Requirement           | Minimum Version                                       | Notes                                  |
| --------------------- | ----------------------------------------------------- | -------------------------------------- |
| Python                | 3.11+                                                 | Declared in `requires-python`        |
| C++20 Compiler        | GCC 11.3+ (Linux), Clang (macOS), MSVC (Windows)      | Checked in `CMakeLists.txt`          |
| CMake                 | 3.27+                                                 | Required by `cmake_minimum_required` |
| Ninja                 | Latest pip release                                    | Default fast build generator           |
| Free Disk Space       | 10 GB+                                                | Initial build takes 30 to 60 minutes   |
| Optional GPU Toolkits | CUDA + cuDNN 9.0+, ROCm 4.0+ (Linux), or Intel oneAPI | Omit for CPU-only builds               |

## Quick Start: Full Editable Source Build

Run these steps from your terminal to compile C++ extensions and link Python files in place.

1. Clone the repository and initialize all Git submodules.

```bash
git clone https://github.com/pytorch/pytorch
cd pytorch
git submodule sync
git submodule update --init --recursive
```

2. Create and activate a Python virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install the development and build dependencies.

```bash
pip install --group dev
```

4. On Linux, install Intel Math Kernel Library (MKL) headers, and optionally install Triton for `torch.compile`.

```bash
pip install mkl-static mkl-include
make triton
```

5. On Linux with AMD ROCm, transpile CUDA sources to HIP before building.

```bash
python tools/amd_build/build_amd.py
```

6. Build and install PyTorch in editable mode with `spin` or `pip`.

```bash
spin develop
# Equivalent pip command:
python -m pip install --no-build-isolation -v -e .
```

> **Note:** Do not call `python setup.py develop`. As documented in [setup.py](../setup.py), `setup.py` is deprecated and scheduled for removal in PyTorch 2.18.

7. For fast CPU-only iteration, disable unused components as shown in [CONTRIBUTING.md](../CONTRIBUTING.md).

```bash
USE_CUDA=0 BUILD_TEST=0 USE_MKLDNN=0 USE_DISTRIBUTED=0 \
USE_FBGEMM=0 USE_XNNPACK=0 USE_FLASH_ATTENTION=0 \
python -m pip install --no-build-isolation -v -e .
```

## Fast Path: Pure-Python Development

Use `tools/nightly.py` to edit Python files without a local C++ compiler.

1. Check out a nightly branch and download matching pre-built binaries.

```bash
./tools/nightly.py checkout -b my-nightly-branch
# Add --cuda or --rocm if you need GPU binaries.
```

2. Activate the generated virtual environment.

```bash
source venv/bin/activate
```

## Verify, Test, and Lint

Run these commands from the repository root after your install finishes.

1. Verify that `torch` imports and executes tensor math.

```bash
python -c "import torch; print(torch.__version__, torch.tensor([1.0]) + 2.0)"
```

2. Run a filtered Python test suite through `spin test`, which invokes `pytest`.

```bash
spin test test/test_nn.py -k Linear -v
```

3. Run a single `unittest` class or method directly.

```bash
python test/test_torch.py
python test/test_jit.py TestJit.test_Sequential
```

4. Run Continuous Integration (CI) suite orchestration via `test/run_test.py`.

```bash
spin test --ci -i test_torch
```

5. Run a compiled C++ Google Test binary when `BUILD_TEST` is enabled.

```bash
./build/bin/test_jit --gtest_filter=ContainerAliasingTest.MayContainAlias
```

6. Run `spin` linters before committing changes.

```bash
spin quicklint   # Lint changed files
spin quickfix    # Autofix changed files
spin lint        # Fast linters on all files, slow on changed
```

## Environment Variables

[cmake/EnvVarForwarding.cmake](../cmake/EnvVarForwarding.cmake) forwards any variable starting with `BUILD_`, `USE_`, or `CMAKE_` into CMake. Forwarded environment variables override `-C` flags, `pyproject.toml`, and `build/CMakeCache.txt`.

### Essential Build Variables

| Variable              | Effect                                                 | Default / Example           |
| --------------------- | ------------------------------------------------------ | --------------------------- |
| `USE_CUDA`          | Enable or disable NVIDIA CUDA build                    | `USE_CUDA=0`              |
| `USE_ROCM`          | Enable or disable AMD ROCm build                       | `USE_ROCM=0`              |
| `USE_XPU`           | Enable or disable Intel GPU build                      | `USE_XPU=0`               |
| `MAX_JOBS`          | Parallel compile jobs (`CMAKE_BUILD_PARALLEL_LEVEL`) | `MAX_JOBS=8`              |
| `DEBUG`             | Build with `-O0 -g` debug symbols                    | `DEBUG=1`                 |
| `REL_WITH_DEB_INFO` | Build optimized binaries with debug info               | `REL_WITH_DEB_INFO=1`     |
| `BUILD_TEST`        | Build C++ test binaries under `build/bin`            | `BUILD_TEST=0`            |
| `CMAKE_GENERATOR`   | Select CMake build tool                                | `CMAKE_GENERATOR=Ninja`   |
| `PYTORCH_VARIANT`   | Isolate build tree under `build/<variant>/`          | `cpu`, `cu132`, `xpu` |

### Advanced and Test Variables

| Variable                              | Effect                                           | Source                               |
| ------------------------------------- | ------------------------------------------------ | ------------------------------------ |
| `TORCH_CUDA_ARCH_LIST`              | Target CUDA compute architectures                | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| `PYTORCH_ROCM_ARCH`                 | Target AMD GPU architectures                     | `cmake/public/utils.cmake`         |
| `USE_CPU_VECTORIZATION`             | Disable SIMD variants for faster dispatch builds | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| `USE_PRECOMPILED_HEADERS`           | Cache `<ATen/ATen.h>` AST during builds        | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| `SKBUILD_EDITABLE_REBUILD`          | Auto-rebuild C++ on `import torch`             | [pyproject.toml](../pyproject.toml)   |
| `TORCH_NATIVE_AOT`                  | Disable stage-2 native AOT kernel export         | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| `TORCH_LOGS`                        | Filter compiler logs (`+dynamo,+inductor`)     | `torch/_logging/_internal.py`      |
| `TORCH_SHOW_DISPATCH_TRACE`         | Print C++ dispatcher calls at runtime            | `Dispatcher.cpp`                   |
| `PYTORCH_TESTING_DEVICE_EXCEPT_FOR` | Exclude devices from device-generic tests        | `common_utils.py`                  |
| `PYTORCH_TEST_OMIT_SKIPPED`         | Hide skipped tests from test output              | `common_utils.py`                  |
