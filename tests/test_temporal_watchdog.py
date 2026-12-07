import gzip
import json
import os
import sys
import time

import psutil
import pytest

from scripts import run_temp_budget as watchdog


@pytest.mark.skipif(os.name != "nt", reason="Windows process-tree accounting")
def test_watchdog_kills_tree_and_keeps_cumulative_charge(tmp_path):
    child_record = tmp_path / "pid"
    command = [sys.executable, "-c",
               "import subprocess,sys,time; from pathlib import Path; "
               "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
               "Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)", str(child_record)]
    ledger = tmp_path / "budget.json"
    policy = dict(prior_seconds=123, pilot_seconds=45, budget_seconds=171)
    assert watchdog.run(ledger, policy, command, tmp_path) == 124
    state = json.loads(ledger.read_bytes())
    assert state["attempts"][0]["status"] == "budget_stop"
    assert state["attempts"][0]["charged_seconds"] >= 3
    pid = int(child_record.read_text())
    deadline = time.monotonic() + 3
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(pid)
    assert watchdog.run(ledger, policy, command, tmp_path) == 124
    assert len(json.loads(ledger.read_bytes())["attempts"]) == 1
    with pytest.raises(ValueError, match="frozen budget"):
        watchdog.run(ledger, dict(policy, prior_seconds=0), command, tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows cumulative ledger")
def test_watchdog_resumes_after_unclean_lease(tmp_path):
    ledger = tmp_path / "budget.json"
    policy = dict(prior_seconds=10, pilot_seconds=3, budget_seconds=30)
    watchdog.save(ledger, {"policy": policy, "attempts": [{"status": "running", "charged_seconds": 5.0}]})
    assert watchdog.run(ledger, policy, [sys.executable, "-c", "pass"], tmp_path) == 0
    old, new = json.loads(ledger.read_bytes())["attempts"]
    assert old == {"status": "interrupted", "charged_seconds": 5.0}
    assert new["status"] == "complete" and new["charged_seconds"] > 0


def test_projection_charges_calibration_once_and_checks_both_milestones(tmp_path):
    state = {"policy": {"budget_seconds": 1000}}
    for offset in range(0, 256, 8):
        assert not watchdog.check_projections(state, tmp_path, 200 + offset)
        path = tmp_path / f"seed-7-offset-{offset:03}.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(world_count=8, elapsed_seconds=8)) + "\n")
    assert watchdog.check_projections(state, tmp_path, 740)
    assert state["projections"]["80"]["projected_seconds"] == 968
    assert state["projections"]["256"]["projected_seconds"] == 1252
    assert watchdog.check_projections(state, tmp_path, 0)
