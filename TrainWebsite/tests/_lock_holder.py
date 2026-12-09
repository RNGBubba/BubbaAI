"""Child process for test_status_lock.py: hold the lock for a while."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.lockfile import file_lock  # noqa: E402


def main() -> int:
    target = Path(sys.argv[1])
    seconds = float(sys.argv[2])
    with file_lock(target, timeout=10):
        print("locked", flush=True)
        time.sleep(seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
