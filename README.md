# Comfy Kitchen

Fast kernel library for Diffusion inference with multiple compute backends (CUDA, AMD HIP, Hygon DCU, Triton, Ascend NPU, CPU).

## Backend Capabilities Matrix

| Function                    | eager | cuda | triton | hip | ascend |
|-----------------------------|-------|------|--------|-----|-----|
| `quantize_per_tensor_fp8`   | ✓     | ✓    | ✓      | ✓   |     |
| `dequantize_per_tensor_fp8` | ✓     | ✓    | ✓      | ✓   |     |
| `stochastic_rounding_fp8`   | ✓     | ✓    |        | ✓   |     |
| `quantize_nvfp4`            | ✓     | ✓    | ✓      |     |     |
| `dequantize_nvfp4`          | ✓     | ✓    | ✓      | ✓   |     |
| `scaled_mm_nvfp4`           | ✓     | ✓    |        |     |     |
| `quantize_mxfp8`            | ✓     | ✓    | ✓      |     |     |
| `dequantize_mxfp8`          | ✓     |      |        | ✓   |     |
| `scaled_mm_mxfp8`           | ✓     |      |        |     |     |
| `adaln`                     | ✓     | ✓    | ✓      | ✓   |     |
| `rms_adaln`                 | ✓     | ✓    | ✓      | ✓   |     |
| `na3d`                      | ✓     | ✓    | ✓      | ✓   |     |
| `na2d`                      | ✓     | ✓    | ✓      | ✓   |     |
| `sol_attn`                  | ✓     | ✓    |        | ✓   |     |
| `int8_attention`            |       | ✓    |        | ✓   |     |
| `apply_rope`                | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `apply_rope1`               | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `apply_rope_split_half`     | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `apply_rope_split_half1`    | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope`                  | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope1`                 | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope_split_half`       | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope_split_half1`      | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `quantize_int8_rowwise`     | ✓     | ✓    | ✓      | ✓   | ✓   |
| `quantize_int8_tensorwise`  | ✓     | ✓    |        | ✓   | ✓   |
| `quantize_and_rotate_rowwise` | ✓   | ✓    | ✓      | ✓   | ✓*  |
| `quantize_int8_convrot_weight` | ✓  | ✓    |        | ✓   |     |
| `dequantize_int8_simple`    | ✓     | ✓    |        | ✓   | ✓   |
| `dequantize_int8_simple_dtype` | ✓  | ✓    |        | ✓   | ✓   |
| `dequantize_int8_convrot_weight_dtype` | ✓ | ✓ |    | ✓   |     |
| `int8_linear`               | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `gemv_awq_w4a16`            | ✓     | ✓    |        | ✓   |     |
| `quantize_svdquant_w4a4`    | ✓     | ✓    |        | ✓   |     |
| `scaled_mm_svdquant_w4a4`   | ✓     | ✓    |        | ✓   |     |
| `convrot_w4a4_linear`       | ✓     | ✓    |        | ✓   | ✓*  |
| `quantize_convrot_w4a4_weight` | ✓  | ✓    |        | ✓   |     |
| `dequantize_convrot_w4a4_weight` | ✓ | ✓   |        | ✓   |     |
| `delaunay3d`                |       | ✓    |        | ✓   |     |
| `mesh_bvh`                  |       | ✓    |        | ✓   |     |
| `closest_point_on_mesh`     |       | ✓    |        | ✓   |     |
| `closest_hit_on_mesh`       |       | ✓    |        | ✓   |     |
| `connected_components`      |       | ✓    |        | ✓   |     |
| `edge_collapse_checks`      |       | ✓    |        | ✓   |     |
| `min_cut`                   |       | ✓    |        | ✓   |     |

Each of the eight rope entries also has an in-place form (`apply_rope_`, `rms_rope_split_half1_`, ...) with the same backend coverage as the row above.

* Ascend RoPE support requires a `torch_npu.npu_rotary_mul` schema with `rotary_mode`; RMS-RoPE additionally requires `torch_npu.npu_rms_norm`. Ascend support for `quantize_and_rotate_rowwise` requires `torch_npu.npu_rotate_quant`; `int8_linear` requires `torch_npu.npu_dynamic_quant` and `torch_npu.npu_quant_matmul`, while `convrot_w4a4_linear` requires only `torch_npu.npu_quant_matmul`. These capabilities are registered only when the corresponding operator is available.

---

## Supported Backends

### 1. Hygon DCU (HIP Backend)

This repository includes custom hardware support for Hygon DCU accelerator cards belonging to the gfx9 family (`gfx906` / `gfx928` / `gfx938`).

* **Hardware Core**: Hygon DCUs expose proprietary matrix cores through the `v_mmac_*` instruction family (wavefront size 64), differing from AMD RDNA's `v_wmma_*` (wavefront size 32).
* **Architecture Targets**:
  * `gfx906`: Hygon Z100 series (requires `+mmop2-insts` for i8/b16 MMAC)
  * `gfx928`: Hygon K100 series (`mmop2` enabled by default)
  * `gfx938`: Next-generation Hygon DCU
* **Ported Kernels**:
  * Fast RoPE and RMS-RoPE variants
  * Fused AdaLN and RMS-AdaLN
  * INT8 GEMM and dynamic quantization
  * ConvRot W4A4 and SVDQuant W4A4 linear
  * SageAttention INT8 and Flash Attention decode
  * Neighborhood Attention (NA3D)

### 2. NVIDIA CUDA Backend

Custom CUDA C kernels targeting NVIDIA GPUs:
* FP8 per-tensor and stochastic rounding
* NVFP4 block quantization and GEMM (Blackwell SM >= 10.0)
* MXFP8 block quantization (Blackwell SM >= 10.0)
* SVDQuant W4A4 and ConvRot W4A4
* AdaLN, RoPE, Neighborhood Attention, and Delaunay 3D mesh operations

### 3. AMD ROCm Backend

HIP backend targeting AMD GPUs:
* AMD RDNA3/3.5 (`gfx11xx`) and RDNA4 (`gfx12xx`) WMMA matrix cores
* AMD RDNA2 (`gfx103x`) non-WMMA elementwise kernels

### 4. Triton Backend

Triton JIT-compiled kernels for portable GPU execution.

### 5. Huawei Ascend Backend

Native `torch_npu` operators for Ascend NPU hardware.

### 6. Eager Backend

Pure PyTorch reference implementation for CPU and unsupported configurations.

---

## Quantized Tensors

The library provides `QuantizedTensor`, a `torch.Tensor` subclass that transparently intercepts PyTorch operations and dispatches them to optimized quantized kernels when available.

| Layout | Format | HW Requirement | Description |
|---|---|---|---|
| `TensorCoreFP8Layout` | FP8 E4M3 | SM >= 8.9 (Ada) | Per-tensor scaling, 1:1 element mapping |
| `TensorCoreNVFP4Layout` | NVFP4 E2M1 | SM >= 10.0 (Blackwell) | Block quantization with 16-element blocks |
| `TensorCoreMXFP8Layout` | MXFP8 E4M3 | SM >= 10.0 (Blackwell) | Block quantization with 32-element blocks, E8M0 scales |

```python
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout

# Quantize a tensor
x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
qt = QuantizedTensor.from_float(x, TensorCoreFP8Layout)

# Operations dispatch to optimized kernels automatically
output = torch.nn.functional.linear(qt, weight_qt)

# Dequantize back to float
dq = qt.dequantize()
```

---

## Building and Installation

### Build Requirements

* **Python**: >= 3.10 (Python 3.11 recommended for DCU)
* **PyTorch**: >= 2.5.0 (Torch with ROCm/DTK for DCU, or CUDA for NVIDIA)
* **CMake**: >= 3.26
* **Ninja**: >= 1.10
* **nanobind**: >= 2.0.0
* **Hygon DTK** (for DCU builds): DTK >= 24.04 (located at `/opt/dtk`)
* **CUDA Toolkit** (for CUDA builds): CUDA >= 12.8 (located at `CUDA_HOME`)

---

### Method 1: Building for Hygon DCU (HIP Backend)

#### Environment Preparation

Before compiling, activate the Hygon DTK environment and verify that the HSA header link is present:

```bash
# Activate Hygon DTK and CUDA-compatible environment
source /opt/dtk/env.sh
source /opt/dtk/cuda/env.sh

# Ensure HSA header path is accessible
if [ ! -d "/opt/hyhal/include" ] && [ -d "/opt/dtk/.hyhal/include" ]; then
    ln -s /opt/dtk/.hyhal/include /opt/hyhal/include
fi
```

#### Build Option A: Build and Package as Wheel (Recommended)

1. **Build for the current machine's DCU card**:
   ```bash
   python setup.py bdist_wheel --hip --no-cuda
   ```

2. **Build a universal multi-DCU Fat Binary (compatible with Z100, K100, and next-gen)**:
   ```bash
   export COMFY_HIP_ARCHS="gfx906;gfx928;gfx938"
   python setup.py bdist_wheel --hip --no-cuda
   ```

3. **Install the generated wheel**:
   ```bash
   pip install --force-reinstall --no-deps dist/comfy_kitchen-*.whl
   ```

#### Build Option B: Build via CMake Directly

```bash
cmake -S comfy_kitchen/backends/hip -B build/hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DPython_EXECUTABLE=$(which python) \
  -DCOMFY_HIP_ARCHS="gfx906;gfx928;gfx938"

cmake --build build/hip

# Copy the compiled shared library to the package
SITE_PKGS=$(python -c "import site; print(site.getsitepackages()[0])")
cp build/hip/_C.*.so "$SITE_PKGS/comfy_kitchen/backends/hip/"
```

---

### Method 2: Building for NVIDIA CUDA

```bash
# Standard installation with CUDA support
pip install .

# Or build wheel with custom CUDA architectures
python setup.py build_ext --cuda-archs="80;89;90a" bdist_wheel
```

---

### Method 3: Building CPU-Only (Pure Python)

```bash
# Build pure Python wheel without native GPU extensions
python setup.py bdist_wheel --no-cuda --no-hip
```

---

### Summary of Setup Options

| Option | Command | Description | Default |
|---|---|---|---|
| `--no-cuda` | `python setup.py bdist_wheel --no-cuda` | Disable CUDA backend | Enabled |
| `--hip` | `python setup.py bdist_wheel --hip` | Enable HIP backend explicitly | Auto-detect |
| `--no-hip` | `python setup.py bdist_wheel --no-hip` | Disable HIP backend | Disabled |
| `--hip-archs=...` | `python setup.py build_ext --hip-archs="gfx906;gfx928;gfx938"` | Specify target HIP architectures | Detected visible GPU |
| `--cuda-archs=...` | `python setup.py build_ext --cuda-archs="80;89"` | Specify target CUDA compute capabilities | Standard presets |
| `--debug-build` | `python setup.py build_ext --debug-build` | Compile with debug symbols | Release |

---

## Verification

### Verifying Hygon DCU Acceleration

Run the following Python test to verify that the HIP extension is loaded and DCU matrix core acceleration is active:

```python
import torch
import comfy_kitchen as ck
import comfy_kitchen.backends.hip as hip

print("HIP Extension Available:", hip._EXT_AVAILABLE)
print("DCU v_mmac Matrix Core Active:", hip.has_wmma())

# Test RoPE execution on DCU
device = "cuda"
b, h, n, d = 1, 8, 16, 64
xq = torch.randn(b, h, n, d, dtype=torch.float16, device=device)
xk = torch.randn(b, h, n, d, dtype=torch.float16, device=device)
freqs = torch.randn(b, 1, n, d // 2, 2, 2, dtype=torch.float32, device=device)

with ck.use_backend("hip"):
    out_q, out_k = ck.apply_rope(xq, xk, freqs)

with ck.use_backend("eager"):
    ref_q, ref_k = ck.apply_rope(xq, xk, freqs)

diff_q = (out_q - ref_q).abs().max().item()
diff_k = (out_k - ref_k).abs().max().item()
print(f"Diff vs CPU reference: q={diff_q:.6f}, k={diff_k:.6f}")
assert diff_q < 1e-2 and diff_k < 1e-2
print("All hardware tests passed on Hygon DCU!")
```

---

## Quick Start

```python
import comfy_kitchen as ck
import torch

# Automatic backend selection (hip -> cuda -> triton -> eager)
x = torch.randn(100, 100, device="cuda")
scale = torch.tensor([1.0], device="cuda")
result = ck.quantize_per_tensor_fp8(x, scale)

# List available backends
print(ck.list_backends())

# Force eager fallback
result = ck.quantize_per_tensor_fp8(x, scale, backend="eager")

# Temporarily switch backend context
with ck.use_backend("triton"):
    result = ck.quantize_per_tensor_fp8(x, scale)
```

---

## Testing

Run unit tests with pytest:

```bash
# Run all tests
pytest

# Run HIP dispatch tests
pytest tests/test_hip_dispatch.py -v
```

---

## License

Apache-2.0. See LICENSE and NOTICE for copyright and attribution details.
