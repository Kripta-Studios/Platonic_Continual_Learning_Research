"""Run the registered G-TEMP panel with a cumulative Windows job deadline."""

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
LEASE_SECONDS = 5.0


def save(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def writer_lock(path):
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    # A Windows byte-range lock is released even when the watchdog is killed.
    with path.with_suffix(".lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        yield


@contextmanager
def process_tree(command, cwd):
    """Assign the worker to a kill-on-close Windows job before starting the CLI."""
    from ctypes import wintypes as wt

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", wt.DWORD), ("min_ws", ctypes.c_size_t), ("max_ws", ctypes.c_size_t),
            ("active", wt.DWORD), ("affinity", ctypes.c_size_t),
            ("priority", wt.DWORD), ("scheduling", wt.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
                    ("memory_limits_and_peaks", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    proc = None
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        # The base interpreter starts directly. A Windows venv launcher itself
        # spawns a Python process and would introduce a race before assignment.
        bootstrap = ("import subprocess,sys;"
                     "sys.exit(subprocess.call(sys.argv[1:]) if sys.stdin.buffer.read(1)==b'X' else 1)")
        proc = subprocess.Popen([sys._base_executable, "-I", "-S", "-c", bootstrap, *command],
                                cwd=cwd, stdin=subprocess.PIPE,
                                env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONHASHSEED": "0"})
        if not kernel.AssignProcessToJobObject(job, int(proc._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        proc.stdin.write(b"X")
        proc.stdin.close()
        yield proc
    finally:
        kernel.CloseHandle(job)
        if proc is not None:
            if not proc.stdin.closed:
                proc.stdin.close()
            proc.wait()


def check_projections(state, checkpoints, charged):
    """Project only future world work, adding all actual charges exactly once."""
    from pcl.temporal_checkpoints import BLOCK_SIZE

    if checkpoints is None:
        return False
    records = state.setdefault("projections", {})
    # First completed block at >=10% of all 768 worlds, then end of seed 7.
    for worlds in (BLOCK_SIZE * math.ceil(0.1 * 768 / BLOCK_SIZE), 256):
        key = str(worlds)
        if key in records:
            if records[key]["stop"]:
                return True
            continue
        if not (checkpoints / f"seed-7-offset-{worlds - BLOCK_SIZE:03}.jsonl.gz").is_file():
            continue
        block_seconds = 0.0
        for offset in range(0, worlds, BLOCK_SIZE):
            with gzip.open(checkpoints / f"seed-7-offset-{offset:03}.jsonl.gz", "rt", encoding="utf-8") as handle:
                header = json.loads(handle.readline())
            duration = header["elapsed_seconds"]
            if header["world_count"] != BLOCK_SIZE or not math.isfinite(duration) or duration <= 0:
                raise ValueError("Invalid temporal checkpoint timing")
            block_seconds += duration
        projected = charged + block_seconds / worlds * (768 - worlds)
        stop = projected > 1.25 * state["policy"]["budget_seconds"]
        records[key] = dict(worlds=worlds, block_seconds=block_seconds, charged_seconds=charged,
                            projected_seconds=projected, stop=stop)
        print(f"G-TEMP projection at {worlds}/768 worlds: {projected:.2f} s", flush=True)
        if stop:
            return True
    return False


def run(ledger, policy, command, cwd, checkpoints=None):
    with writer_lock(ledger):
        state = json.loads(ledger.read_bytes()) if ledger.exists() else {"policy": policy, "attempts": []}
        if state["policy"] != policy:
            raise ValueError("The frozen budget or output identity changed")
        for previous in state["attempts"]:
            if previous["status"] == "running":
                previous["status"] = "interrupted"
                save(ledger, state)
        used = policy["prior_seconds"] + policy["pilot_seconds"] + sum(
            attempt["charged_seconds"] for attempt in state["attempts"]
        )
        remaining = policy["budget_seconds"] - used
        if check_projections(state, checkpoints, used):
            save(ledger, state)
            print("G-TEMP projection exceeded the 125% limit", flush=True)
            return 124
        if remaining <= 0:
            print("G-TEMP cumulative budget exhausted", flush=True)
            return 124
        started = time.monotonic()
        attempt = {"start_utc": datetime.now(timezone.utc).isoformat(), "command": command,
                   "status": "running", "charged_seconds": min(remaining, LEASE_SECONDS)}
        state["attempts"].append(attempt)
        save(ledger, state)
        try:
            with process_tree(command, cwd) as proc:
                while True:
                    elapsed = time.monotonic() - started
                    if elapsed >= remaining:
                        code, status = 124, "budget_stop"
                        break
                    if check_projections(state, checkpoints, used + elapsed):
                        code, status = 124, "projection_stop"
                        break
                    # Checkpoint a short lease in advance. A hard shutdown
                    # charges the outstanding lease and cannot refund work.
                    attempt["charged_seconds"] = min(remaining, elapsed + LEASE_SECONDS)
                    save(ledger, state)
                    wait = max(0.0, attempt["charged_seconds"] - (time.monotonic() - started))
                    try:
                        code = proc.wait(timeout=wait)
                    except subprocess.TimeoutExpired:
                        continue
                    status = "complete" if code == 0 else "failed"
                    break
        except BaseException:
            attempt.update(status="interrupted", charged_seconds=time.monotonic() - started)
            save(ledger, state)
            raise
        elapsed = time.monotonic() - started
        attempt.update(status=status, returncode=code, charged_seconds=elapsed,
                       end_utc=datetime.now(timezone.utc).isoformat())
        save(ledger, state)
        print(f"G-TEMP {status}, attempt {elapsed:.2f} s, cumulative {used + elapsed:.2f} s", flush=True)
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--budget-hours", type=float, required=True)
    parser.add_argument("--prior-seconds", type=float, required=True)
    parser.add_argument("--pilot-seconds", type=float, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    seconds = args.budget_hours * 3600
    if not all(math.isfinite(x) and x >= 0 for x in (seconds, args.prior_seconds, args.pilot_seconds)) or seconds == 0:
        parser.error("Expected a positive finite budget and nonnegative finite prior charges")
    ledger = args.ledger or out.parent / "exploratory" / out.name / "temp-budget.json"
    sys.path.insert(0, str(ROOT))
    from pcl.temporal_checkpoints import directory

    lock = (out / "lock_state.json").read_bytes()
    policy = dict(budget_seconds=seconds, prior_seconds=args.prior_seconds, pilot_seconds=args.pilot_seconds,
                  output=str(out), lock_sha256=hashlib.sha256(lock).hexdigest(), pythonhashseed=0)
    command = [sys.executable, "-u", "-m", "pcl.stream_v2", "--phase3", "--k-witness", "1",
               "--calibrate-n", "128", "--seeds", "7", "17", "29", "--out", str(out)]
    return run(ledger, policy, command, ROOT, directory(out, json.loads(lock), "cuda"))


if __name__ == "__main__":
    sys.exit(main())
