"""Check the public result archive using only the Python standard library."""
from hashlib import sha256
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "results/SHA256SUMS"
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root / "results"):
            raise ValueError(f"Outside the results directory: {relative}")
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            sys.exit(f"Missing or modified result: {relative}")
        checked += 1
    print(f"Verified {checked} public artifacts")


if __name__ == "__main__":
    main()

