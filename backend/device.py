"""Execution-device selection for PyTorch (Apple Silicon aware).

``QADT_DEVICE`` = ``auto`` (default) | ``cpu`` | ``mps`` | ``cuda``.

* **Classical PyTorch models** (RUL LSTM/GRU/CNN-LSTM/Transformer, IMS autoencoders; float32) use the selected
  device. ``auto`` prefers CUDA, then Apple's MPS, then CPU. Measured on an Apple M4 at the training batch size
  (256): MPS was 1.1× (GRU) to 7.7× (CNN-LSTM) faster than CPU.
* **Quantum sequence models and all circuit simulation** (PennyLane ``default.qubit``, Qiskit ``Statevector``) run
  on the **CPU**: they use float64, which MPS does not support, and neither simulator runs on the Apple GPU.
  The published quantum results were produced on the CPU.

Results trained on MPS are not bit-identical to CPU results (different kernels and summation order); set
``QADT_DEVICE=cpu`` to reproduce CPU-trained numbers exactly.
"""

from __future__ import annotations

import os
import platform
from functools import lru_cache

ENV_DEVICE = "QADT_DEVICE"
CHOICES = ("auto", "cpu", "mps", "cuda")


def _requested() -> str:
    v = os.environ.get(ENV_DEVICE, "auto").strip().lower() or "auto"
    if v not in CHOICES:
        raise ValueError(f"{ENV_DEVICE}={v!r}; expected one of {CHOICES}")
    return v


def classical_device() -> str:
    """Device for float32 classical PyTorch training/inference."""
    import torch

    want = _requested()
    has_cuda = torch.cuda.is_available()
    has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if want == "cpu":
        return "cpu"
    if want == "cuda":
        if not has_cuda:
            raise RuntimeError(f"{ENV_DEVICE}=cuda but CUDA is not available")
        return "cuda"
    if want == "mps":
        if not has_mps:
            raise RuntimeError(f"{ENV_DEVICE}=mps but MPS is not available (needs Apple Silicon + a recent PyTorch)")
        return "mps"
    return "cuda" if has_cuda else "mps" if has_mps else "cpu"


def quantum_device() -> str:
    """Quantum circuits are always simulated on the CPU (float64; no GPU simulator support)."""
    return "cpu"


@lru_cache(maxsize=1)
def hardware_report() -> dict:
    import torch

    mps_built = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_built()
    mps_ok = mps_built and torch.backends.mps.is_available()
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        import subprocess

        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5).stdout.strip() or cpu
            mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                     timeout=5).stdout.strip() or 0)
        except Exception:
            mem = 0
    else:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else 0
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu, "cpus": os.cpu_count(),
            "memory_gb": round(mem / 2**30, 1) if mem else None, "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available(), "mps_built": mps_built,
            "mps_available": mps_ok, "requested": _requested(), "classical_device": classical_device(),
            "quantum_device": quantum_device()}
