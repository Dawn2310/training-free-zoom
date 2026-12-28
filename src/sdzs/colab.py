"""Colab session helpers: Drive, a hard time limit and automatic disconnect.

Two safety nets stop a session from burning compute units:

* ``start_watchdog(hours)`` runs in a background thread from the first cell; when the
  limit is reached it flushes Drive and releases the runtime, whatever is running.
* ``ColabSession`` wraps a stage: it logs to Drive, writes a summary with elapsed time
  and estimated CU, and releases the runtime when the stage ends, also on errors
  (the traceback is in the log file on Drive). Interrupting a cell by hand
  (KeyboardInterrupt) keeps the runtime.

This module imports only the standard library at import time so the first notebook
cell can use it before installing anything.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from typing import Any

_watchdog: threading.Timer | None = None
_log = logging.getLogger("sdzs")


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def disconnect(reason: str, grace_seconds: int = 60) -> None:
    """Flush Drive, then release the Colab runtime (the VM is deleted)."""
    message = f"[sdzs] Disconnecting runtime: {reason}"
    print(message, flush=True)
    _log.warning(message)
    for handler in _log.handlers:
        handler.flush()
    if not in_colab():
        return
    try:
        from google.colab import drive

        drive.flush_and_unmount()
    except Exception as error:  # noqa: BLE001 - Drive may already be unmounted
        print(f"[sdzs] Drive flush skipped: {error}", flush=True)
    try:
        from google.colab import runtime

        runtime.unassign()
    except Exception as error:  # noqa: BLE001
        print(f"[sdzs] runtime.unassign failed: {error}", flush=True)
    # If the runtime is still alive (e.g. the browser tab was closed), stop computing at least.
    time.sleep(grace_seconds)
    os._exit(0)


def start_watchdog(hours: float, enabled: bool = True) -> None:
    """Hard session limit; call it in the first cell after mounting Drive."""
    global _watchdog
    cancel_watchdog()
    if not enabled or not in_colab():
        return
    _watchdog = threading.Timer(hours * 3600, disconnect, kwargs={"reason": f"session limit of {hours} h reached"})
    _watchdog.daemon = True
    _watchdog.start()
    print(f"[sdzs] Watchdog armed: runtime will be released after {hours} h", flush=True)


def cancel_watchdog() -> None:
    global _watchdog
    if _watchdog is not None:
        _watchdog.cancel()
        _watchdog = None


def require_gpu(expected: str | None) -> str:
    """Fail fast (inside a session, so the runtime is released) when the wrong accelerator is attached."""
    from .utils import gpu_kind

    kind = gpu_kind()
    if expected and kind != expected:
        raise RuntimeError(f"Expected a {expected} runtime but got {kind}; change Runtime > Change runtime type")
    return kind


class ColabSession:
    """Context manager around one pipeline stage."""

    def __init__(self, cfg: Any, stage: str, auto_disconnect: bool | None = None):
        self.cfg = cfg
        self.stage = stage
        self.auto_disconnect = cfg.colab.auto_disconnect if auto_disconnect is None else auto_disconnect
        self.started = time.time()

    def deadline(self, hours: float, margin_minutes: float = 15.0) -> float:
        """Soft deadline for long loops: ``hours`` from now, and before the watchdog fires."""
        hard = self.started + self.cfg.colab.max_session_hours * 3600 - margin_minutes * 60
        return min(time.time() + hours * 3600, hard)

    def __enter__(self) -> ColabSession:
        from .utils import RunPaths, setup_logging

        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self.run = RunPaths.from_config(self.cfg)
        self.run.init(self.cfg)
        self.log_file = self.run.logs / f"{self.stage}_{self.stamp}.log"
        setup_logging(self.log_file)
        _log.info("Stage %s started (run %s)", self.stage, self.cfg.run_name)
        self.started = time.time()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        from .utils import estimate_cu, gpu_kind, save_json

        elapsed = time.time() - self.started
        cu = estimate_cu(elapsed, self.cfg.colab.cu_per_hour)
        status = "ok" if exc_type is None else exc_type.__name__
        if exc_type is not None:
            _log.error("Stage %s failed:\n%s", self.stage, "".join(traceback.format_exception(exc_type, exc, tb)))
        _log.info("Stage %s: %s after %.1f min on %s (~%s CU)", self.stage, status, elapsed / 60, gpu_kind(),
                  "n/a" if cu is None else f"{cu:.2f}")
        save_json({"stage": self.stage, "status": status, "minutes": elapsed / 60, "gpu": gpu_kind(),
                   "estimated_cu": cu}, self.run.logs / f"{self.stage}_{self.stamp}_summary.json")
        if self.auto_disconnect and exc_type is not KeyboardInterrupt:
            disconnect(f"stage {self.stage} finished with status {status}")
        return False
