"""Verify the original files against the local inventory. Ignore new outputs."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    inventory = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    errors = []
    for name, expected in inventory.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            errors.append(f"Missing or invalid path: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Changed: {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(inventory)} files.")


if __name__ == "__main__":
    main()
