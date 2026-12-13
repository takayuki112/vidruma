"""Confirm CUDA works and report free VRAM. Exit code 1 if CUDA is unavailable."""

import sys
import time

import torch


def main() -> int:
    print(f"torch {torch.__version__}  (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        print("FAIL: CUDA not available")
        return 1

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    free, total = torch.cuda.mem_get_info(dev)
    print(f"GPU: {props.name}  (compute {props.major}.{props.minor})")
    print(f"VRAM: {free / 2**30:.2f} GiB free / {total / 2**30:.2f} GiB total")

    # Small fp16 matmul to make sure kernels actually run.
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tflops = 20 * 2 * 2048**3 / dt / 1e12
    assert torch.isfinite(c).all()
    print(f"fp16 matmul OK: {tflops:.1f} TFLOPS")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
