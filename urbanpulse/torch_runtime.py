"""Initialize the CPU backend once, before fitting or scoring any network."""
from __future__ import annotations

import platform

import torch
from torch import nn

__all__ = ["nn", "torch"]

# The oneDNN LSTM kernel can issue unsupported instructions on older x86 CPUs
# and QEMU's baseline CPU. Use PyTorch's portable recurrent kernel on those CPUs.
if platform.machine().lower() in {"x86_64", "amd64"} and torch.backends.cpu.get_cpu_capability() in {"DEFAULT", "NO AVX"}:
    torch.backends.mkldnn.enabled = False
