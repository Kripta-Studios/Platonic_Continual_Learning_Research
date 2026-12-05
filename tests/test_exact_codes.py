import json
import subprocess
import sys

import pytest

from pcl.exact_codes import PackedCodes, pack, unpack


def test_all_code_values_round_trip():
    for value in range(10_000):
        label = f"{value:04d}"
        assert unpack(pack(label)) == label
    assert pack("0739") == b"\x02\xe3"


@pytest.mark.parametrize("invalid", ["739", "00739", "٠٧٣٩", "0739 ", "-739", 739])
def test_rejects_noncanonical_values(invalid):
    with pytest.raises(ValueError):
        pack(invalid)


def test_cli_reopens_at_each_temporal_step(tmp_path):
    db = tmp_path / "demo.sqlite"

    def run(*args):
        process = subprocess.run(
            [sys.executable, "-m", "pcl.exact_codes", "--db", str(db), *args],
            check=True, capture_output=True, text=True,
        )
        return json.loads(process.stdout)

    assert run("ask", "demo")["completion"] is None
    original = run("write", "demo", "0739")["tick"]
    assert run("ask", "demo")["completion"] == "0739"
    replacement = run("write", "demo", "0071")["tick"]
    assert run("ask", "demo")["completion"] == "0071"
    assert run("ask", "demo", "--as-of", str(original))["completion"] == "0739"
    assert run("retract", "demo")["status"] == "retracted"
    assert run("ask", "demo")["completion"] is None
    assert run("ask", "demo", "--as-of", str(replacement))["completion"] == "0071"
    assert run("retract", "demo")["status"] == "no_active_record"
    with PackedCodes(db) as store:
        assert store.db.execute("SELECT payload FROM access_code_events ORDER BY tick").fetchall() == [
            (pack("0739"),), (pack("0071"),), (None,),
        ]


def test_stream_uses_only_explicitly_accepted_event(tmp_path):
    def event(tick, label, relation="access code"):
        return {"observed_at": tick, "event_id": f"id-{tick}", "subject": "demo",
                "relation": relation, "operation": "replace" if label else "retract", "value": label}

    path = tmp_path / "stream.sqlite"
    with PackedCodes(path) as store:
        store.import_stream([event(1, "0739"), event(2, "0001"), event(3, None), event(4, "red", "color")])
    with PackedCodes(path) as store:
        assert store.by_event("id-1") == "0739"
        assert store.by_event("id-2") == "0001"
        assert store.lookup("demo")["completion"] is None
        with pytest.raises(ValueError):
            store.by_event("id-3")
        with pytest.raises(ValueError):
            store.by_event("id-4")
