# Unique Ideas and Design Principles

PyTorch enforces strict memory, header, dispatch, and build invariants that look surprising at first glance. This guide explains why those rules exist and shows what to do instead, linking to [02-technical-concepts.md](02-technical-concepts.md) for underlying mechanics.

## 1. Strict `TensorImpl` Memory Budget

Production training runs hold up to 400 million live tensors, so one extra 64-bit field adds 3.2 GB of RAM (`c10/core/TensorImpl.h`). A compile-time `static_assert` inside `C10_TensorImpl_Size_Check_Dummy_Class` fails the build if `TensorImpl` grows past its byte budget. See [Tensor Handle, TensorImpl, and StorageImpl](02-technical-concepts.md#tensor-storage) for the struct layout.

```cpp
// Do: store rare or optional state in extra_meta_ or AutogradMeta.
if (!extra_meta_) {
  extra_meta_ = std::make_unique<ExtraMeta>();
}

// Don't: add a direct member field to c10::TensorImpl without updating size checks.
// int64_t my_rare_flag_ = 0;
```

## 2. Header Isolation with `TensorBase` and Per-Operator Headers

Including `<ATen/Functions.h>` pulls every generated signature from `native_functions.yaml`, forcing 1,000+ C++ files to recompile on any schema edit. New kernels break header coupling using `TensorBase` (`TensorBase.h`) and per-operator headers. Implementations also define `AT_PER_OPERATOR_HEADERS` or `TORCH_ASSERT_NO_OPERATORS` (`BinaryOpsKernel.cpp`). See [Schemas and Codegen](02-technical-concepts.md#schemas-codegen) for how those headers are generated.

```cpp
// Do: include only the operator headers you call and accept TensorBase.
#include <ATen/core/TensorBase.h>
#include <ATen/ops/add.h>

// Don't: include the monolithic <ATen/Functions.h> header in new kernels.
// #include <ATen/Functions.h>
```

## 3. Factored `DispatchKeySet` and Hoisted `ADInplaceOrView` Guards

Packing backends and functionalities separately inside a 64-bit `DispatchKeySet` (`c10/core/DispatchKeySet.h`) prevents quadratic bitset growth as backends multiply. Similarly, `VariableType` hoists `AutoDispatchBelowADInplaceOrView` (`c10/core/DispatchKey.h`). That guard lets functional ops skip an extra `ADInplaceOrView` dispatch. See [The Multi-Dispatch Engine](02-technical-concepts.md#dispatcher) for how keys combine.

```cpp
// Do: compose backend and functionality keys and redispatch below the current key.
auto ks = c10::DispatchKeySet({c10::DispatchKey::CPUBit, c10::DispatchKey::Dense});

// Don't: allocate dedicated functionality bits per backend or skip redispatch guards.
```

## 4. C++ Core Isolation and Single-Initialization `torch`

C++ `Node` and `Variable` objects avoid holding Python references (`torch/csrc/autograd/README.md`). That separation lets `libtorch` run without Python. Only `PyNode` and `pyobj_slot_` bridge back to Python objects. On the Python side, `torch/__init__.py` sets `sys._torch_import_started` to block `importlib.reload(torch)`, because re-running module init corrupts C++ singletons. See [Autograd Graph and Engine](02-technical-concepts.md#autograd) for the C++ boundary.

```python
# Do: restart the Python process to pick up a fresh torch state.
import torch

# Don't: reload torch in-process after initialization.
# importlib.reload(torch)  # Raises ImportError
```

## 5. Explicit Rebuilds and Single-Source Env Forwarding

Editable installs in [pyproject.toml](../pyproject.toml) set `mode = "redirect"` with `rebuild = false` because auto-rebuilding adds ~25 seconds to every `import torch`. Environment forwarding in [cmake/EnvVarForwarding.cmake](../cmake/EnvVarForwarding.cmake) reads `os.environ` via Python so shell semicolons or newlines never corrupt CMake caches. See [00-setup.md](00-setup.md) for the exact build commands and `PYTORCH_VARIANT`.

```bash
# Do: rebuild explicitly and isolate toolkits with PYTORCH_VARIANT.
PYTORCH_VARIANT=cpu spin develop

# Don't: invoke deprecated setup.py or expect dropping an env var to clear CMakeCache.txt.
# python setup.py develop
```

## 6. Composable Python Dispatch and Safe Runtime Checks

`TorchDispatchMode` (`torch/utils/_python_dispatch.py`) stacks composably and intercepts factory functions that tensor subclasses miss. Meanwhile, `torch.library.custom_op` keeps custom kernels compatible with `torch.compile`. For runtime safety, [pyproject.toml](../pyproject.toml) enables Ruff rule `S101` (`assert` is stripped under `python -O`). Code must raise `AssertionError` explicitly instead of adding `# noqa: S101`. See [Python Extensibility Protocols](02-technical-concepts.md#extensibility) for protocol details.

```python
# Do: raise AssertionError explicitly so checks survive python -O.
if not isinstance(x, torch.Tensor):
    raise AssertionError(f"expected Tensor, got {type(x)}")

# Don't: silence Ruff S101 with a noqa comment.
# assert isinstance(x, torch.Tensor)  # noqa: S101
```
