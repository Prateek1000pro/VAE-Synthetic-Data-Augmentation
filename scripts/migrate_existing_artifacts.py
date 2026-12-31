"""Builds read-only registry/index.json pointing to existing outputs/ and runs/.

Never modifies, copies, deletes, or overwrites any existing research artifacts.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vae_aug.registry.manager import write_registry_index  # noqa: E402


def main() -> None:
    dest = write_registry_index(repo_root=ROOT)
    print(f"Wrote read-only registry index: {dest}")


if __name__ == "__main__":
    main()
