# PyTorch Developer Learning Guide

This guide explains the architecture, runtime mechanics, and design principles of PyTorch (`2.17.0a0` in [version.txt](../version.txt)). Follow the four files in order to build a clear mental model from local setup to core C++ internals.

## Project Summary

- PyTorch provides GPU-accelerated tensor computation and a tape-based reverse-mode automatic differentiation (autograd) engine.
- The codebase pairs a Python frontend (`torch`) with a C++ tensor runtime (`c10` and ATen, short for A Tensor Library).
- Build-time code generation (`torchgen`) reads YAML operator schemas to emit C++ dispatch tables, autograd wrappers, and Python bindings.
- `scikit-build-core` builds the package through the Python Enhancement Proposal (PEP) 517 interface in [pyproject.toml](../pyproject.toml).
- `torch.compile` adds a three-stage compiler stack: TorchDynamo, Ahead-Of-Time (AOT) Autograd, and TorchInductor.

## Reading Order

| Order | File | Focus | Best For |
| --- | --- | --- | --- |
| 1 | [00-setup.md](00-setup.md) | Prerequisites, source build, test commands, and environment variables | Getting a local build and test loop running |
| 2 | [01-architecture-and-flow.md](01-architecture-and-flow.md) | Directory tree, layered architecture, and a full `torch.add` trace | Seeing how Python calls reach C++ kernels |
| 3 | [02-technical-concepts.md](02-technical-concepts.md) | Storage, dispatcher, schemas, autograd, extensibility, and compiler | Learning the six core runtime abstractions |
| 4 | [03-unique-ideas-and-principles.md](03-unique-ideas-and-principles.md) | Non-obvious constraints, trade-offs, and Do vs. Don't rules | Avoiding common C++, Python, and build pitfalls |

## Diagram Index

| Diagram | Linked From | What It Shows |
| --- | --- | --- |
| [diagrams/architecture.svg](diagrams/architecture.svg) | [01-architecture-and-flow.md](01-architecture-and-flow.md) | Four-group layered architecture and build-time codegen rail |
| [diagrams/end-to-end-flow.svg](diagrams/end-to-end-flow.svg) | [01-architecture-and-flow.md](01-architecture-and-flow.md) | Forward and backward trace of `torch.add` and `loss.backward` |
| [diagrams/concept-map.svg](diagrams/concept-map.svg) | [02-technical-concepts.md](02-technical-concepts.md) | Relationships among storage, dispatch, autograd, and compiler |

## Coverage & Gaps

### Inspected in Depth (Architectural Spine)

| Area | Inspected Files |
| --- | --- |
| Build & Tooling | `pyproject.toml`, `setup.py`, `CMakeLists.txt`, `cmake/EnvVarForwarding.cmake`, `cmake/Codegen.cmake`, `Makefile`, `requirements.txt`, `requirements-build.txt`, `.spin/cmds.py`, `version.txt`, `README.md`, `CONTRIBUTING.md`, `GLOSSARY.md` |
| Core Tensor & Dispatch | `c10/core/TensorImpl.h`, `c10/core/StorageImpl.h`, `c10/core/DispatchKey.h`, `c10/core/DispatchKeySet.h`, `aten/src/ATen/core/TensorBase.h`, `aten/src/ATen/core/dispatch/Dispatcher.h` |
| Schemas & Codegen | `aten/src/ATen/native/native_functions.yaml`, `aten/src/ATen/native/README.md`, `tools/autograd/derivatives.yaml`, `torchgen/gen.py`, `tools/autograd/gen_variable_type.py`, `tools/autograd/gen_python_functions.py` |
| Python Bridge & Autograd | `torch/__init__.py`, `torch/_tensor.py`, `torch/csrc/stub.c`, `torch/csrc/Module.cpp`, `torch/csrc/autograd/python_variable.h`, `torch/csrc/autograd/python_variable.cpp`, `torch/csrc/autograd/variable.h`, `torch/csrc/autograd/engine.h`, `torch/csrc/autograd/python_engine.cpp`, `torch/csrc/autograd/README.md`, `torch/autograd/__init__.py`, `torch/autograd/graph.py` |
| Extensibility & Compiler | `torch/library.py`, `torch/utils/_python_dispatch.py`, `torch/nn/modules/module.py`, `torch/fx/graph_module.py`, `torch/_dynamo/eval_frame.py`, `torch/_functorch/aot_autograd.py`, `torch/_inductor/compile_fx.py`, `torch/distributed/distributed_c10d.py` |
| Test Infrastructure | `test/run_test.py`, `torch/testing/_internal/common_utils.py` |

### Sampled and Skipped

| Category | Scope | Examples |
| --- | --- | --- |
| Sampled | 1 operator family | `aten/src/ATen/native/BinaryOps.cpp`, `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`, `aten/src/ATen/native/ufunc/add.h` |
| Sampled | 1 test suite (out of 200+) | `test/test_torch.py` |
| Skipped | Vendored, legacy, CI, and fixtures | `third_party/`, `caffe2/`, `android/`, `binaries/`, `benchmarks/`, `docs/`, `.ci/`, `.github/` |

### Unconfirmed Gaps

- Live C++ compilation and test runs were not executed during this read-only documentation pass.
- Windows Microsoft Visual C++ (MSVC), Intel GPU (XPU), and AMD ROCm HIPify steps (`tools/amd_build/build_amd.py`) come from manifests without local execution.
- Legacy TorchScript internals (`torch/csrc/jit/`) and the `functorch/` compatibility package were not inspected in depth.
