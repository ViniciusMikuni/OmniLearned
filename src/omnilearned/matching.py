"""Exact rectangular assignment on NVIDIA GPUs, without an assignment package.

The shortest-augmenting-path Hungarian algorithm runs entirely inside a CUDA
kernel: one cooperative thread block per event, with columns searched in
parallel. FP32 input costs are promoted to FP64 for all dual/slack arithmetic;
FP64 costs are also accepted without narrowing their precision.
There is no auction tolerance, iteration approximation, cost-matrix download,
or CPU polling of the augmentation loop. Equal-cost optima may choose different
indices from SciPy, as with any independent exact assignment implementation.

Only PyTorch and Python's standard library are imported. NVRTC and the CUDA
driver are shared libraries from the CUDA environment, not Python dependencies.
No nvcc, C++ compiler, Ninja, Triton, or extra pip installation is needed at run
time. NVRTC compilation and module loading happen once per process/device.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import importlib.util
import os
from pathlib import Path

import torch

_CUDA_SOURCE = r"""
// Hungarian shortest augmenting paths, with deterministic free-column-first
// tie breaking. A row is a truth particle; a column is a learned slot.
__device__ __forceinline__ bool better(double a, int afree, int ai,
                                      double b, int bfree, int bi) {
    return a < b || (a == b && (afree > bfree ||
                              (afree == bfree && ai < bi)));
}

extern "C" __global__ void omnilearned_hungarian(
    const float* costs, const unsigned char* masks, long long* assignments,
    double* doubles, int* integers, int* statuses, int rows, int cols) {
    const int event = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int width = cols + 1;
    const double infinity = 1.7976931348623157e308;
    const float* cost = costs + (long long)event * rows * cols;
    const unsigned char* mask = masks + (long long)event * rows;
    long long* assignment = assignments + (long long)event * rows;
    double* u = doubles + (long long)event * (rows + 1 + 2 * width);
    double* v = u + rows + 1;
    double* slack = v + width;
    int* p = integers + (long long)event * (3 * width);
    int* way = p + width;
    int* used = way + width;
    int* status = statuses + event;
    __shared__ double warp_value[4], delta;
    __shared__ int warp_index[4], warp_free[4], next_column;

    for (int r = tid; r <= rows; r += nt) u[r] = 0.0;
    for (int r = tid; r < rows; r += nt) assignment[r] = -1;
    for (int j = tid; j <= cols; j += nt) { v[j] = 0.0; p[j] = 0; }
    if (tid == 0) {
        int count = 0;
        for (int r = 0; r < rows; ++r) count += mask[r] != 0;
        *status = count <= cols ? 0 : 1;
    }
    __syncthreads();
    if (*status) return;

    for (int row = 1; row <= rows; ++row) {
        if (!mask[row - 1]) continue;
        if (tid == 0) p[0] = row;
        for (int j = tid; j <= cols; j += nt) {
            used[j] = 0; slack[j] = infinity; way[j] = 0;
        }
        __syncthreads();
        int column = 0, searches = 0;
        while (true) {
            if (tid == 0) used[column] = 1;
            __syncthreads();
            const int current_row = p[column];
            double best = infinity;
            int best_index = 2147483647, best_free = 0;
            for (int j = tid + 1; j <= cols; j += nt) {
                if (used[j]) continue;
                const double raw = (double)cost[(long long)(current_row - 1) * cols + j - 1];
                if (!(raw > -1.e300 && raw < 1.e300)) atomicExch(status, 2);
                const double reduced = raw - u[current_row] - v[j];
                if (reduced < slack[j]) { slack[j] = reduced; way[j] = column; }
                const int free_column = p[j] == 0;
                if (better(slack[j], free_column, j, best, best_free, best_index)) {
                    best = slack[j]; best_index = j; best_free = free_column;
                }
            }

            // Two-level warp reduction; all 128 threads execute every shuffle.
            const int lane = tid & 31, warp = tid >> 5;
            for (int offset = 16; offset; offset >>= 1) {
                const double other = __shfl_down_sync(0xffffffff, best, offset);
                const int oi = __shfl_down_sync(0xffffffff, best_index, offset);
                const int of = __shfl_down_sync(0xffffffff, best_free, offset);
                if (lane + offset < 32 && better(other, of, oi, best, best_free, best_index)) {
                    best = other; best_index = oi; best_free = of;
                }
            }
            if (!lane) { warp_value[warp] = best; warp_index[warp] = best_index; warp_free[warp] = best_free; }
            __syncthreads();
            if (!warp) {
                best = lane < 4 ? warp_value[lane] : infinity;
                best_index = lane < 4 ? warp_index[lane] : 2147483647;
                best_free = lane < 4 ? warp_free[lane] : 0;
                for (int offset = 16; offset; offset >>= 1) {
                    const double other = __shfl_down_sync(0xffffffff, best, offset);
                    const int oi = __shfl_down_sync(0xffffffff, best_index, offset);
                    const int of = __shfl_down_sync(0xffffffff, best_free, offset);
                    if (lane + offset < 32 && better(other, of, oi, best, best_free, best_index)) {
                        best = other; best_index = oi; best_free = of;
                    }
                }
                if (!lane) {
                    delta = best; next_column = best_index;
                    if (best_index > cols || best == infinity) atomicExch(status, 3);
                }
            }
            __syncthreads();
            if (*status) return;

            // Each used column owns a different row, including the new root.
            // Snapshot termination before the barrier: thread 0 can start
            // augmenting p immediately after it, ahead of another warp.
            const int chosen_column = next_column;
            const bool finished = p[chosen_column] == 0;
            for (int j = tid; j <= cols; j += nt) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else slack[j] -= delta;
            }
            __syncthreads();
            column = chosen_column;
            if (finished) break;
            if (++searches > cols) { if (!tid) *status = 3; return; }
        }

        if (tid == 0) {
            while (column != 0) {
                const int previous = way[column];
                p[column] = p[previous];
                column = previous;
            }
        }
        __syncthreads();
    }
    for (int j = tid + 1; j <= cols; j += nt)
        if (p[j]) assignment[p[j] - 1] = j - 1;
}
"""


def _nvrtc_candidates():
    """Find CUDA's NVRTC without depending on a particular pip/conda layout."""
    # Prefer the NVRTC already loaded by this process's PyTorch installation.
    maps = Path("/proc/self/maps")
    if maps.exists():
        for line in maps.read_text().splitlines():
            path = line.split()[-1]
            if "/libnvrtc" in path and "builtins" not in path and ".so" in path:
                yield path
    found = ctypes.util.find_library("nvrtc")
    if found:
        yield found
    yield "libnvrtc.so"
    if torch.version.cuda:
        major = torch.version.cuda.split(".")[0]
        yield f"libnvrtc.so.{major}"
    torch_dir = Path(torch.__file__).resolve().parent
    roots = [
        torch_dir / "lib",
        torch_dir.parent / "nvidia/cuda_nvrtc/lib",
        torch_dir.parent / "nvidia/cu13/lib",
        Path("/usr/local/cuda/lib64"),
    ]
    for package in ("nvidia.cuda_nvrtc", "nvidia.cu13"):
        try:
            spec = importlib.util.find_spec(package)
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec and spec.submodule_search_locations:
            roots += [Path(p) / "lib" for p in spec.submodule_search_locations]
    roots += [
        Path(p) for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p
    ]
    for name in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(name):
            roots += [Path(os.environ[name]) / "lib64", Path(os.environ[name]) / "lib"]
    for root in roots:
        yield from (str(p) for p in sorted(root.glob("libnvrtc.so*")))
        yield from (str(p) for p in sorted(root.glob("libnvrtc-*.so*")))


@functools.lru_cache(maxsize=1)
def _nvrtc_library():
    errors = []
    for candidate in dict.fromkeys(_nvrtc_candidates()):
        try:
            library = ctypes.CDLL(candidate)
            break
        except OSError as exc:
            errors.append(str(exc))
    else:
        version = torch.version.cuda or "13.0"
        package = (
            "nvidia-cuda-nvrtc"
            if int(version.split(".")[0]) >= 13
            else "nvidia-cuda-nvrtc-cu12"
        )
        raise RuntimeError(
            "GPU Hungarian matching needs libnvrtc from the CUDA environment. "
            "Load the CUDA module matching PyTorch or expose its library directory "
            f'through LD_LIBRARY_PATH; alternatively pip install "{package}=={version}.*". '
            "No matching package is required. " + "; ".join(errors[-2:])
        )
    ptr = ctypes.c_void_p
    signatures = {
        "nvrtcCreateProgram": [
            ctypes.POINTER(ptr),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
        ],
        "nvrtcCompileProgram": [ptr, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
        "nvrtcGetProgramLogSize": [ptr, ctypes.POINTER(ctypes.c_size_t)],
        "nvrtcGetProgramLog": [ptr, ptr],
        "nvrtcGetPTXSize": [ptr, ctypes.POINTER(ctypes.c_size_t)],
        "nvrtcGetPTX": [ptr, ptr],
        "nvrtcDestroyProgram": [ctypes.POINTER(ptr)],
        "nvrtcGetErrorString": [ctypes.c_int],
    }
    for name, args in signatures.items():
        fn = getattr(library, name)
        fn.argtypes, fn.restype = args, ctypes.c_int
    library.nvrtcGetErrorString.restype = ctypes.c_char_p
    return library


def _compile_ptx(capability: tuple[int, int], use_double: bool = False) -> bytes:
    """Compile without a GPU; also used by the offline CUDA compilation test."""
    nvrtc = _nvrtc_library()

    def check(code):
        if code:
            raise RuntimeError("NVRTC: " + nvrtc.nvrtcGetErrorString(code).decode())

    program = ctypes.c_void_p()
    source = (
        _CUDA_SOURCE.replace("const float*", "const double*")
        if use_double
        else _CUDA_SOURCE
    )
    check(
        nvrtc.nvrtcCreateProgram(
            ctypes.byref(program),
            source.encode(),
            b"omnilearned_hungarian.cu",
            0,
            None,
            None,
        )
    )
    try:
        flags = [
            f"--gpu-architecture=compute_{capability[0]}{capability[1]}".encode(),
            b"--std=c++14",
            b"--fmad=false",
        ]
        options = (ctypes.c_char_p * len(flags))(*flags)
        code = nvrtc.nvrtcCompileProgram(program, len(flags), options)
        if code:
            size = ctypes.c_size_t()
            check(nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)))
            log = ctypes.create_string_buffer(size.value)
            check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(
                "GPU Hungarian kernel compilation failed:\n" + log.value.decode()
            )
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)))
        ptx = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetPTX(program, ptx))
        return ptx.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


@functools.lru_cache(maxsize=None)
def _cuda_kernel(device_index: int, use_double: bool = False):
    driver = ctypes.CDLL("libcuda.so.1")
    ptr = ctypes.c_void_p
    for name, args in {
        "cuModuleLoadData": [ctypes.POINTER(ptr), ptr],
        "cuModuleGetFunction": [ctypes.POINTER(ptr), ptr, ctypes.c_char_p],
        "cuLaunchKernel": [
            ptr,
            *([ctypes.c_uint] * 7),
            ptr,
            ctypes.POINTER(ptr),
            ctypes.POINTER(ptr),
        ],
        "cuGetErrorName": [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
        "cuGetErrorString": [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
    }.items():
        fn = getattr(driver, name)
        fn.argtypes, fn.restype = args, ctypes.c_int

    def check(code):
        if code:
            name, message = ctypes.c_char_p(), ctypes.c_char_p()
            driver.cuGetErrorName(code, ctypes.byref(name))
            driver.cuGetErrorString(code, ctypes.byref(message))
            raise RuntimeError(
                f"GPU Hungarian CUDA error {code}: {name.value!r}: {message.value!r}"
            )

    with torch.cuda.device(device_index):
        ptx = _compile_ptx(torch.cuda.get_device_capability(device_index), use_double)
        module, kernel = ptr(), ptr()
        check(driver.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(ptx)))
        check(
            driver.cuModuleGetFunction(
                ctypes.byref(kernel), module, b"omnilearned_hungarian"
            )
        )
    # Retain the module for this process's lifetime; launches are asynchronous.
    return driver, module, kernel, check


@torch.no_grad()
def gpu_linear_sum_assignment(
    cost: torch.Tensor, row_mask: torch.Tensor
) -> torch.Tensor:
    """Return a CUDA int64 slot index per truth row, or -1 for padded rows.

    ``cost`` has shape (events, padded truth rows, slots), with finite FP32/FP64
    costs for valid truth. Masks can contain holes; padded costs are ignored.
    Every valid row is matched exactly once to a unique column. Events may
    have different multiplicities, including zero. All arrays, workspace and
    output stay on the current PyTorch CUDA stream/device. Invalid inputs
    raise on device (asynchronously) rather than silently invoking SciPy.
    """
    if cost.ndim != 3 or row_mask.shape != cost.shape[:2]:
        raise ValueError("Expected cost (batch, truth, slots) and mask (batch, truth)")
    if not cost.is_cuda or cost.dtype not in (torch.float32, torch.float64):
        raise ValueError("GPU matching requires FP32 or FP64 CUDA costs")
    if row_mask.device != cost.device or row_mask.dtype != torch.bool:
        raise ValueError("GPU matching requires a boolean row mask on the cost device")
    if torch.version.hip is not None:
        raise RuntimeError("This Hungarian kernel requires NVIDIA CUDA")
    batch, rows, cols = cost.shape
    if max(batch, rows, cols) > 2147483646:
        raise ValueError("Assignment dimensions exceed int32 indexing")
    output = torch.full((batch, rows), -1, dtype=torch.int64, device=cost.device)
    if not batch or not rows:
        return output
    with torch.cuda.device(cost.device):
        cost, row_mask = cost.contiguous(), row_mask.contiguous()
        doubles = torch.empty(
            (batch, rows + 1 + 2 * (cols + 1)), dtype=torch.float64, device=cost.device
        )
        integers = torch.empty(
            (batch, 3 * (cols + 1)), dtype=torch.int32, device=cost.device
        )
        status = torch.empty(batch, dtype=torch.int32, device=cost.device)
        driver, module, kernel, check = _cuda_kernel(
            cost.device.index, cost.dtype == torch.float64
        )
        values = [
            ctypes.c_void_p(t.data_ptr())
            for t in (cost, row_mask, output, doubles, integers, status)
        ]
        values += [ctypes.c_int(rows), ctypes.c_int(cols)]
        args = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values]
        )
        stream = torch.cuda.current_stream(cost.device)
        check(
            driver.cuLaunchKernel(
                kernel,
                batch,
                1,
                1,
                128,
                1,
                1,
                0,
                ctypes.c_void_p(stream.cuda_stream),
                args,
                None,
            )
        )
        # The allocator must track external CUDA use on a non-default stream.
        for tensor in (cost, row_mask, output, doubles, integers, status):
            tensor.record_stream(stream)
        torch._assert_async(
            (status == 0).all(),
            "GPU Hungarian failed: too few slots, nonfinite valid costs, "
            "or invalid augmenting path. Check num_part and reconstruction outputs.",
        )
    return output
