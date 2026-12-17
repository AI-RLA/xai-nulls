"""Graceful-shutdown and GPU-teardown helpers for the Slurm batch entrypoints.

Why this exists: Slurm tracks job processes in a cgroup (ProctrackType=proctrack/cgroup).
When a step ends - completed, failed, or scancel'd - slurmd SIGTERMs everything in the
cgroup, waits KillWait=30s, then SIGKILLs. A process sitting in an uninterruptible CUDA
driver call (context teardown, unmapping a large fragmented allocator arena) cannot be
SIGKILLed. If the cgroup is still populated UnkillableStepTimeout later - 60s by the
Slurm default - slurmd reports "Kill task failed" and drains the whole node, even after a
task that exited normally. Turning SIGTERM into an ordinary
Python exception lets finally-blocks release GPU memory and join DataLoader workers
while the process is still in a killable state, and lets long sweeps save partial work.
"""
import contextlib
import gc
import signal

import torch


class JobInterrupted(Exception):
    """Raised in the main thread when Slurm (or the user) asks the job to stop."""


_interrupt_requested = False


def _raise_interrupt(signum, _frame):
    global _interrupt_requested
    # One-shot on purpose. scancel signals every process in the step, and the .sbatch
    # trap forwards a SIGTERM of its own on top of that, so arriving twice is normal.
    # Re-raising on the repeat would abort the very teardown these handlers exist to
    # protect - swallow it and let Slurm's SIGKILL remain the hard backstop.
    if _interrupt_requested:
        return
    _interrupt_requested = True
    raise JobInterrupted(f"received {signal.Signals(signum).name}")


def install_signal_handlers():
    """Turn the first SIGTERM/SIGINT into JobInterrupted so cleanup paths actually run.

    SIGTERM arrives either from scancel (straight to every process in the step) or,
    120s before the walltime, from the --signal=B:TERM@120 trap in the .sbatch wrapper.
    """
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _raise_interrupt)


def cuda_teardown():
    """Release GPU memory promptly so the cgroup empties inside Slurm's kill window.

    gc.collect() first: that drops any dangling DataLoader iterator, whose __del__
    joins the worker processes. Without it the workers can outlive the parent and keep
    the cgroup populated on their own.
    """
    gc.collect()
    if not torch.cuda.is_available():
        return
    # Each step is best-effort: we are often already unwinding from an exception, and
    # a failure here would mask the original one.
    with contextlib.suppress(Exception):
        torch.cuda.synchronize()
    with contextlib.suppress(Exception):
        torch.cuda.empty_cache()
    with contextlib.suppress(Exception):
        torch.cuda.ipc_collect()


@contextlib.contextmanager
def managed_job():
    """Install the signal handlers and guarantee GPU teardown on the way out.

    Entrypoints are expected to catch JobInterrupted themselves, wherever they know what
    partial state is worth saving - their inner handler always wins over this one. The
    catch here is only for a signal landing outside those blocks (during model loading,
    say), so an interrupt exits as 143 rather than an alarming traceback.
    """
    install_signal_handlers()
    try:
        yield
    except JobInterrupted as e:
        print(f"[INFO] {e} during setup/teardown - exiting without saving", flush=True)
        raise SystemExit(128 + signal.SIGTERM) from None
    finally:
        cuda_teardown()
