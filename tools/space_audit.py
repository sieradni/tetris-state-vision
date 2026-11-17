"""Measure run-artifact duplication and, with --apply, reclaim it with hard links.

Hard-linking identical files changes no path, no byte and no digest: every receipt keeps the
artifact it names, while the volume stores one copy. This is the only sanctioned reclaim
operation for run artifacts; receipts, logs and evidence JSON are never touched. See the
space policy in ``docs/DIRECTION.md``.

Default is a read-only report. ``--apply`` links duplicates to the first file of their
content group and verifies the link with ``os.path.samefile``.
"""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

MIN_BYTES = 8 * 1024 * 1024


def digest(path, chunk=4 * 1024 * 1024):
    state = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                return state.hexdigest()
            state.update(block)


def candidates(root, minimum):
    by_size = defaultdict(list)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            info = path.lstat()
        except OSError:
            continue
        if info.st_size >= minimum:
            by_size[info.st_size].append(path)
    return by_size


def audit(root, minimum, apply):
    total_bytes = 0
    duplicate_bytes = 0
    duplicate_files = 0
    linked = 0
    failures = []
    groups = candidates(root, minimum)
    for size, paths in groups.items():
        total_bytes += size * len(paths)
        if len(paths) < 2:
            continue
        by_hash = defaultdict(list)
        for path in paths:
            try:
                by_hash[digest(path)].append(path)
            except OSError as error:
                failures.append({"path": str(path), "error": str(error)})
        for file_hash, same in by_hash.items():
            if len(same) < 2:
                continue
            # A group that is already one inode is no longer reclaimable; count distinct
            # inodes, so a second report after --apply says zero instead of repeating itself.
            distinct = []
            for path in same:
                try:
                    if any(os.path.samefile(path, keeper) for keeper in distinct):
                        continue
                except OSError:
                    pass
                distinct.append(path)
            if len(distinct) < 2:
                continue
            duplicate_files += len(distinct) - 1
            duplicate_bytes += size * (len(distinct) - 1)
            if not apply:
                continue
            keeper = distinct[0]
            for path in distinct[1:]:
                try:
                    # Link under a new name first, then replace atomically: a failed link
                    # never leaves the target missing.
                    temporary = path.with_name(path.name + ".dedupe-link")
                    if temporary.exists():
                        temporary.unlink()
                    os.link(keeper, temporary)
                    os.replace(temporary, path)
                    if not os.path.samefile(keeper, path):
                        raise OSError("link verification failed")
                    linked += 1
                except OSError as error:
                    failures.append({"path": str(path), "keeper": str(keeper),
                                     "error": str(error)})
    return {
        "status": "failed" if failures else "passed",
        "root": str(root),
        "min_bytes": minimum,
        "files_considered": sum(len(paths) for paths in groups.values()),
        "bytes_considered": total_bytes,
        "duplicate_files": duplicate_files,
        "duplicate_bytes": duplicate_bytes,
        "reclaimable_gib": round(duplicate_bytes / 1024 ** 3, 3),
        "applied": bool(apply),
        "linked_files": linked,
        "failures": failures[:20],
        "failure_count": len(failures),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--min-bytes", type=int, default=MIN_BYTES)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"not a directory: {args.root}")
    if args.output and args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    report = audit(args.root, args.min_bytes, args.apply)
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
