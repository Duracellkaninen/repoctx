"""Phase 0 smoke test: one T4 container runs `nvidia-smi` and exits.

Run it through `repoctx smoke` (which estimates cost, checks the budget and logs the job),
never with `modal run` directly.
"""

from __future__ import annotations

from typing import Any

import modal

GPU = "T4"
TIMEOUT_S = 120
CPU_CORES = 1.0
MEMORY_MIB = 1024
# Billing covers container startup too, which the timeout doesn't bound; allow for it.
STARTUP_MARGIN_S = 120
EXPECTED_WALL_S = 90

app = modal.App("repoctx-smoke")
image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, gpu=GPU, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_S)
def nvidia_smi() -> dict[str, Any]:
    import subprocess
    import time

    t0 = time.monotonic()
    proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr[-2000:],
        "seconds": round(time.monotonic() - t0, 3),
    }


def run_remote() -> dict[str, Any]:
    """Run the function once in an ephemeral app; the app (and container) stops on exit."""
    with modal.enable_output(), app.run():
        return nvidia_smi.remote()
