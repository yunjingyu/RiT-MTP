# RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
# https://github.com/yunjingyu/RiT-MTP
# SPDX-License-Identifier: MIT
"""Apply the reviewed RiT-MTP source delta to a fresh, pinned Basalt-Ampere clone."""
from pathlib import Path
import subprocess
import sys

BASE = "a6466b01f247ef7b22c50d92be38ba22b2d1a0e0"
ORIGIN = "24c3a59c6cd7ea2b2cd84e609e03c0ebe44be238"
SOURCE = Path(__file__).resolve().parents[1] / "overlay"


def git(folder, *args, data=None):
    return subprocess.run(["git", "-C", str(folder), *args], check=True,
                          input=data, stdout=subprocess.PIPE).stdout


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/apply.py PATH_TO_BASALT_AMPERE")
    target = Path(sys.argv[1]).resolve(strict=True)
    if git(target, "rev-parse", "HEAD").decode().strip() != BASE:
        raise SystemExit(f"Check out Basalt-Ampere at {BASE} first.")
    if git(target, "rev-parse", "--show-prefix").strip() or git(target, "status", "--porcelain"):
        raise SystemExit("Use the root of a clean Basalt-Ampere checkout.")
    patch = git(SOURCE, "diff", "--binary", "--no-ext-diff", "--no-textconv",
                "--no-renames", "--relative", "--src-prefix=a/", "--dst-prefix=b/",
                ORIGIN, "HEAD", "--", ".")
    if not patch:
        raise SystemExit("No committed changes found. Use a full RiT-MTP clone.")
    git(target, "apply", "--check", "--index", "-", data=patch)
    git(target, "apply", "--index", "-", data=patch)
    print("Applied and staged RiT-MTP. Review with git diff --cached --stat.")


if __name__ == "__main__":
    main()
