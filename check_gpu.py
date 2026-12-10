# Run:  uv run check_gpu.py
# Tells you whether PyTorch can see your NVIDIA GPU, and how to fix it if not.

import torch

print("PyTorch version :", torch.__version__)
print("Built with CUDA :", torch.version.cuda or "NO (CPU-only build)")
print("CUDA available  :", torch.cuda.is_available())

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU             :", p.name, f"({p.total_memory / 1024**3:.1f} GB)")
    x = torch.randn(1000, 1000, device="cuda")
    print("Test on GPU     :", "OK" if (x @ x).isfinite().all() else "FAILED")
elif torch.version.cuda is None:
    print("\nYou have the CPU-only PyTorch. To install the GPU version with uv:")
    print("  1. Keep the [tool.uv.sources] / [[tool.uv.index]] lines in pyproject.toml")
    print("  2. uv sync --reinstall-package torch")
    print("  3. uv run check_gpu.py   (should now say CUDA available: True)")
else:
    print("\nPyTorch has CUDA, but no GPU was found.")
    print("Update your NVIDIA driver and check that `nvidia-smi` works.")
