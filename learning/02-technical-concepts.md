# Core Technical Concepts

Six abstractions power PyTorch across eager execution, custom extensions, and ahead-of-time compilation. Use the concept map below to trace how they connect before reading each section.

![PyTorch Core Concept Map](diagrams/concept-map.svg)

| Concept | What It Solves | Primary Files & Symbols |
| --- | --- | --- |
| [Tensor, TensorImpl, StorageImpl](#tensor-storage) | Separates refcounted handles from views and raw memory | `TensorBase.h`, `TensorImpl.h`, `StorageImpl.h` |
| [Multi-Dispatch Engine](#dispatcher) | Routes ops across devices and modes without combinatorial bloat | `DispatchKey.h`, `DispatchKeySet.h`, `Dispatcher.h` |
| [Schemas & Codegen](#schemas-codegen) | Generates C++ dispatch, autograd, and Python from YAML | `native_functions.yaml`, `torchgen/gen.py`, `ufunc/add.h` |
| [Autograd Graph & Engine](#autograd) | Records dynamic forward graphs and runs reverse-mode gradients | `variable.h`, `derivatives.yaml`, `engine.h` |
| [Python Extensibility](#extensibility) | Intercepts or registers ops from Python cleanly | `_tensor.py`, `_python_dispatch.py`, `torch/library.py` |
| [Compiler Pipeline](#compiler-stack) | Captures Python frames and compiles fused GPU/CPU kernels | `_dynamo/eval_frame.py`, `aot_autograd.py`, `compile_fx.py` |

## Tensor Handle, `TensorImpl`, and `StorageImpl` {#tensor-storage}

`at::TensorBase` (`TensorBase.h`) and `at::Tensor` are lightweight smart-pointer handles for tensor objects. Multiple tensor handles can point to one `c10::TensorImpl`, and multiple views can share one `c10::StorageImpl` (`c10/core/StorageImpl.h`). `StorageImpl` owns the raw `DataPtr`. `TensorImpl` (`c10/core/TensorImpl.h`) stores shapes, strides, offsets, data type, device, dispatch keys, and autograd metadata.

```cpp
// From aten/src/ATen/core/TensorBase.h
explicit TensorBase(
    c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl> tensor_impl)
    : impl_(std::move(tensor_impl)) {
  TORCH_CHECK(impl_.get(), "TensorImpl with nullptr is not supported");
}
```

## The Multi-Dispatch Engine (`DispatchKeySet` and `Dispatcher`) {#dispatcher}

PyTorch packs dispatch targets into a 64-bit `c10::DispatchKeySet` (`c10/core/DispatchKeySet.h`) instead of allocating one bit per backend-functionality pair. It separates lower `BackendComponent` bits from upper functionality bits in `c10/core/DispatchKey.h`. On every call, `c10::Dispatcher` (`Dispatcher.h`) ORs input keysets with thread-local storage (TLS) masks. It picks the highest-priority bit and runs unboxed `call` or boxed `callBoxed`.

```cpp
// From c10/core/DispatchKeySet.h
auto dense_cpu_ks = DispatchKeySet({DispatchKey::CPUBit, DispatchKey::Dense});
dense_cpu_ks.has(DispatchKey::CPU);    // true
dense_cpu_ks.has(DispatchKey::CPUBit); // true
dense_cpu_ks.has(DispatchKey::Dense);  // true
```

## Declarative Operator Schemas and Code Generation (`torchgen`) {#schemas-codegen}

Every native operator is declared once in `aten/src/ATen/native/native_functions.yaml` with its signature, mutability annotations (`Tensor(a!)`), and dispatch targets. During CMake configuration (`cmake/Codegen.cmake`), `torchgen/gen.py` parses these schemas to emit C++ operator headers, registration tables, and structured kernel wrappers. Structured kernels share shape checks (`TORCH_META_FUNC2`) while delegating inner math to tiny templates such as `at::native::ufunc::add`.

```yaml
# From aten/src/ATen/native/native_functions.yaml
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  structured_delegate: add.out
  variants: function, method
```

```cpp
// From aten/src/ATen/native/ufunc/add.h
template <typename T>
C10_HOST_DEVICE C10_ALWAYS_INLINE T add(T self, T other, T alpha) {
  return self + alpha * other;
}
```

## Reverse-Mode Autograd Graph and Engine {#autograd}

In C++, `Variable` is an alias for `at::Tensor` (`torch/csrc/autograd/variable.h`). When `requires_grad` is enabled, a tensor lazily allocates `AutogradMeta` and a `VersionCounter` to detect unsafe in-place mutations. Forward kernels record `Node` objects connected by `Edge` links. `Engine::execute` (`torch/csrc/autograd/engine.h`) then evaluates those nodes via `ReadyQueue`.

```yaml
# From tools/autograd/derivatives.yaml
- name: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  self: handle_r_to_c(self.scalar_type(), grad)
  other: handle_r_to_c(other.scalar_type(), maybe_multiply(grad, alpha.conj()))
  result: self_t + maybe_multiply(other_t, alpha)
```

## Python Extensibility Protocols {#extensibility}

PyTorch exposes three Python hooks so libraries can extend tensors and operators without editing C++ core files.

- **`__torch_function__`** (`torch/overrides.py`): Intercepts high-level `torch` API calls when an argument is a custom tensor-like object.
- **`TorchDispatchMode`** (`torch/utils/_python_dispatch.py`): Pushes a mode onto a C++ thread-local stack to intercept every ATen dispatch in `__torch_dispatch__`, including factory functions.
- **`torch.library`** (`torch/library.py`): Registers custom operator schemas, fake shape kernels, and backend implementations inside `c10::Dispatcher`.

```python
from torch.utils._python_dispatch import TorchDispatchMode

class LogOpsMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print(func)
        return func(*args, **(kwargs or {}))
```

## The `torch.compile` Compiler Pipeline {#compiler-stack}

`torch.compile` (`torch/__init__.py`) accelerates eager Python code through three staged Intermediate Representation (IR) transformations.

1. **TorchDynamo** (`torch/_dynamo/eval_frame.py`): Hooks frame evaluation via `set_eval_frame` to trace Python bytecode. It emits an FX `GraphModule` (`torch/fx/graph_module.py`) with runtime guards.
2. **AOTAutograd** (`torch/_functorch/aot_autograd.py`): Runs `aot_stage1_graph_capture` and `aot_stage2_compile` to functionalize views and mutations. It traces joint forward and backward FX graphs ahead of time.
3. **TorchInductor** (`torch/_inductor/compile_fx.py`): Calls `compile_fx` to lower FX graphs into fused Triton GPU kernels or C++ OpenMP loops wrapped in `CompiledFxGraph`.
