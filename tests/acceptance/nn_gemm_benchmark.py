"""Measure warm resident FP32 matrix multiplication against cuBLAS on Windows."""

import argparse
from contextlib import ExitStack
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from infernux import Engine, compute, nn
from infernux.lib import RuntimeMode


class Matmul(nn.Module):
    def forward(self, a, b):
        return a @ b


def checked(library, name, *argument_types):
    function = getattr(library, name)
    function.argtypes = argument_types
    function.restype = ct.c_int

    def call(*arguments):
        status = function(*arguments)
        if status != 0:
            raise RuntimeError(f"{name} returned {status}")

    return call


def cublas_gemm(bin_path, a, b, scope):
    scope.enter_context(os.add_dll_directory(str(bin_path)))
    version = max(int(path.stem.rsplit("_", 1)[1]) for path in bin_path.glob("cublas64_*.dll"))
    cuda = ct.WinDLL(str(bin_path / f"cudart64_{version}.dll"))
    blas = ct.WinDLL(str(bin_path / f"cublas64_{version}.dll"))
    ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
    malloc = checked(cuda, "cudaMalloc", ct.POINTER(ptr), size)
    free = checked(cuda, "cudaFree", ptr)
    copy = checked(cuda, "cudaMemcpy", ptr, ptr, size, integer)
    synchronize = checked(cuda, "cudaDeviceSynchronize")
    create = checked(blas, "cublasCreate_v2", ct.POINTER(ptr))
    destroy = checked(blas, "cublasDestroy_v2", ptr)
    math_mode = checked(blas, "cublasSetMathMode", ptr, integer)
    sgemm = checked(blas, "cublasSgemm_v2", ptr, integer, integer, integer, integer, integer,
                    ct.POINTER(ct.c_float), ptr, integer, ptr, integer, ct.POINTER(ct.c_float), ptr, integer)
    handle = ptr()
    create(ct.byref(handle))
    scope.callback(destroy, handle)
    math_mode(handle, 2)  # CUBLAS_PEDANTIC_MATH

    m, k = a.shape
    _, n = b.shape
    out = np.empty((m, n), dtype=np.float32)
    a_gpu, b_gpu, c_gpu = ptr(), ptr(), ptr()
    for address, array in ((a_gpu, a), (b_gpu, b), (c_gpu, out)):
        malloc(ct.byref(address), array.nbytes)
        scope.callback(free, address)
    copy(a_gpu, a.ctypes.data, a.nbytes, 1)
    copy(b_gpu, b.ctypes.data, b.nbytes, 1)
    one, zero = ct.c_float(1), ct.c_float(0)

    def launch():
        # Row-major C = A @ B appears as column-major C^T = B^T @ A^T.
        sgemm(handle, 0, 0, n, m, k, ct.byref(one), b_gpu, n, a_gpu, k, ct.byref(zero), c_gpu, n)

    def read():
        copy(out.ctypes.data, c_gpu, out.nbytes, 2)
        return out

    return launch, synchronize, read


def measure(launch, synchronize, calls, repeats):
    for _ in range(5):
        launch()
    synchronize()
    durations = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(calls):
            launch()
        synchronize()
        durations.append((perf_counter_ns() - start) / calls)
    return median(durations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-bin", type=Path, required=True, help="Directory containing cuBLAS and cudart DLLs")
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.calls < 1 or args.repeats < 1:
        parser.error("--calls and --repeats must be positive")
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="infernux-gemm-") as project, ExitStack() as engine_scope:
        (Path(project) / "Assets").mkdir()
        engine = Engine(mode=RuntimeMode.Headless)
        engine.init_headless(project, gpu=True)
        engine_scope.callback(engine.exit)
        for m, n, k in ((1, 512, 512), (64, 512, 512), (512, 512, 512), (2048, 2048, 2048)):
            a = rng.standard_normal((m, k), dtype=np.float32)
            b = rng.standard_normal((k, n), dtype=np.float32)
            a_gpu, b_gpu = nn.tensor(a, device="gpu"), nn.tensor(b, device="gpu")
            model = Matmul()
            with nn.no_grad(), ExitStack() as cuda_scope:
                model.prepare(a_gpu, b_gpu)
                launch, sync, read = cublas_gemm(args.cuda_bin, a, b, cuda_scope)
                launch()
                expected = read()
                actual = model(a_gpu, b_gpu).cpu().numpy()
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=5e-4)
                for calls in dict.fromkeys((1, args.calls)):
                    native_ns = measure(lambda: model(a_gpu, b_gpu), compute.synchronize, calls, args.repeats)
                    blas_ns = measure(launch, sync, calls, args.repeats)
                    print(json.dumps({
                        "m": m, "n": n, "k": k, "calls_per_sync": calls,
                        "infernux_us": native_ns / 1000,
                        "cublas_us": blas_ns / 1000,
                        "infernux_gflops": 2 * m * n * k / native_ns,
                        "cublas_gflops": 2 * m * n * k / blas_ns,
                        "max_abs_error": float(np.max(np.abs(actual - expected))),
                    }), flush=True)


if __name__ == "__main__":
    main()
