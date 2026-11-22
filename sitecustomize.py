"""STA-Blackwell process bootstrap for PyTorch 2.7 + Triton 3.5.

Python loads ``sitecustomize`` before importing PyTorch, including in the
TorchInductor compile worker processes.  That is required for the legacy
launcher symbols emitted by PyTorch 2.7 to be available in every worker.  The
file is intentionally kept at the STA project root: it is active only when
the STA launch commands put this directory on ``PYTHONPATH`` and therefore
does not alter the UniVTAC environment.
"""

from __future__ import annotations

import os


def _install_triton_compat() -> None:
    try:
        import triton
        import triton.compiler.compiler as compiler
        from triton.runtime.cache import triton_key

        if not hasattr(compiler, "triton_key"):
            compiler.triton_key = triton_key

        version = tuple(int(part) for part in triton.__version__.split(".")[:2])
        if version >= (3, 5):
            # PyTorch 2.7's Triton 3.5 subprocess compiler returns a kernel
            # object containing an RLock, which cannot cross the worker pickle
            # boundary.  Serial compilation avoids that compatibility bug; it
            # affects startup compilation only and leaves generated-kernel
            # runtime performance unchanged.  Users can override it
            # explicitly when running a newer, fully compatible PyTorch build.
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

        compiled_kernel = compiler.CompiledKernel
        for name in ("launch_enter_hook", "launch_exit_hook", "launch_metadata"):
            if not hasattr(compiled_kernel, name):
                setattr(compiled_kernel, name, None)
    except (ImportError, AttributeError, RuntimeError, ValueError):
        # Keep Python startup usable for CPU-only tools and the original
        # UniVTAC/Triton 3.3 environment.
        return


_install_triton_compat()

