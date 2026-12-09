"""Child process for test_status_lock.py: N locked status updates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.lockfile import update_json  # noqa: E402


def main() -> int:
    folder = Path(sys.argv[1])
    key = sys.argv[2]
    count = int(sys.argv[3])
    for index in range(count):
        update_json(folder / "status.json", **{key: index})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
