# Architecture and Execution Flow

PyTorch layers a Python frontend and compiler stack over a C++ tensor runtime, autograd engine, and hardware-specific kernels. This guide maps the top-level directories and traces one `torch.add` operation from Python to C++ and back through `backward`.

## Top-Level Directory Tree

```text
pytorch/
├── pyproject.toml        # PEP 517 build backend (scikit-build-core) and Ruff config
├── CMakeLists.txt        # Native build entry point for libtorch and torch_python
├── version.txt           # Source version string (2.17.0a0)
├── .spin/                # Developer CLI commands (develop, test, lint)
├── cmake/                # CMake modules: EnvVarForwarding.cmake and Codegen.cmake
├── c10/                  # Core C++ types everywhere (TensorImpl, StorageImpl, DispatchKey)
├── aten/                 # ATen C++ tensor library, native_functions.yaml, CPU/CUDA/MPS kernels
├── torch/                # Python frontend (nn, autograd, fx, _dynamo, _inductor, distributed)
│   └── csrc/             # C++ Python bindings (_C), autograd Engine, and libtorch C++ API
├── torchgen/             # Code generator reading YAML schemas to emit C++ bindings
├── tools/                # Build-time autograd codegen, nightly.py, and testing helpers
├── functorch/            # Legacy composable transform package (core lives in torch/_functorch)
├── caffe2/               # Legacy Caffe2 runtime and CMake glue
├── test/                 # Python (test_*.py) and C++ (test/cpp/) test suites
└── third_party/          # Vendored C++ dependencies (pybind11, oneDNN, sleef, XNNPACK)
```

## Layered Architecture

![PyTorch Layered Architecture](diagrams/architecture.svg)

| Component | Responsibility | Key Files & Symbols |
| --- | --- | --- |
| Python Frontend | User tensor API, `nn.Module`, and `_C` loading | `torch/__init__.py`, `torch/_tensor.py` (`Tensor`), `torch/nn/modules/module.py` (`Module`) |
| Compiler Stack | Bytecode capture, ahead-of-time tracing, kernel codegen | `torch/_dynamo/eval_frame.py`, `torch/_functorch/aot_autograd.py`, `torch/_inductor/compile_fx.py` |
| Python-C++ Bridge | Unpacks Python `Tensor` objects into C++ `at::Tensor` | `torch/csrc/stub.c` (`PyInit__C`), `torch/csrc/Module.cpp` (`initModule`), `python_variable.h` (`THPVariable`) |
| Dispatcher | Routes operator calls by highest-priority `DispatchKey` | `aten/src/ATen/core/dispatch/Dispatcher.h` (`Dispatcher`), `c10/core/DispatchKeySet.h` |
| Autograd Engine | Builds dynamic `Node` graphs and executes backward passes | `torch/csrc/autograd/variable.h`, `engine.h` (`Engine::execute`), `torch/autograd/__init__.py` |
| ATen Native Ops | Shared metadata validation and vectorized device kernels | `aten/src/ATen/native/BinaryOps.cpp` (`TORCH_META_FUNC2`), `aten/src/ATen/native/ufunc/add.h` |
| c10 Core | Minimal tensor implementation, storage, and allocators | `c10/core/TensorImpl.h` (`TensorImpl`), `c10/core/StorageImpl.h` (`StorageImpl`) |
| Codegen Pipeline | Generates dispatch tables, `VariableType`, and bindings | `torchgen/gen.py`, `tools/autograd/gen_variable_type.py`, `gen_python_functions.py` |

See [02-technical-concepts.md](02-technical-concepts.md) for deep explanations of each core abstraction.

## End-to-End Trace: `torch.add` and `loss.backward`

This six-line script exercises forward dispatch, autograd recording, and reverse-mode differentiation on CPU.

```python
import torch

a = torch.tensor([2.0, 3.0], requires_grad=True)
b = torch.tensor([4.0, 5.0], requires_grad=True)
c = torch.add(a, b, alpha=2.0)
loss = c.sum()
loss.backward()
```

![End-to-End Execution Flow](diagrams/end-to-end-flow.svg)

1. Python calls `torch.add`, which `torch/__init__.py` re-exports from `torch._C`. That extension initializes at `PyInit__C` in `torch/csrc/stub.c`.
2. Generated bindings from `tools/autograd/gen_python_functions.py` parse the arguments. `THPVariable_Unpack` then extracts `at::Tensor` handles.
3. `at::add` enters `c10::Dispatcher::call` in `Dispatcher.h`. It combines input `DispatchKeySet` masks with thread-local keys.
4. The highest-priority key selects the autograd kernel. `tools/autograd/gen_variable_type.py` generates this wrapper from `tools/autograd/derivatives.yaml`.
5. The autograd kernel creates an `AddBackward0` node linked to both inputs. It then calls `Dispatcher::redispatch` below autograd.
6. The CPU structured kernel runs `TORCH_META_FUNC2(add, Tensor)` in `BinaryOps.cpp`. It validates `alpha` and builds a `TensorIteratorBase`.
7. The structured loop runs `at::native::ufunc::add` from `ufunc/add.h`. It writes the output tensor and returns it to Python.
8. `c.sum()` records a `SumBackward0` node linked to `AddBackward0`. Calling `loss.backward()` then enters `Tensor.backward` in `torch/_tensor.py`.
9. `Tensor.backward` delegates to `torch.autograd.backward` in `torch/autograd/__init__.py`. That helper validates gradients and calls `_engine_run_backward`.
10. `_engine_run_backward` in `torch/autograd/graph.py` invokes `THPEngine_run_backward` to enter C++.
11. `Engine::execute` (`torch/csrc/autograd/engine.h`) schedules `NodeTask` items onto the ready queue in reverse sequence order.
12. `AddBackward0` evaluates the `derivatives.yaml` formulas. It accumulates [1.0, 1.0] into `a.grad` and [2.0, 2.0] into `b.grad`.
