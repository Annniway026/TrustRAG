"""Run a command on Colab while mirroring its output directory to Google Drive.

Colab can disconnect at any time. Experiment databases stay on local disk
(SQLite on the Drive mount is unreliable) and are copied to Drive with the
SQLite backup API every few minutes, so a resumed run loses at most one
interval of finished questions.

    python -m scripts.colab_run --local runs/x --mirror /content/drive/MyDrive/TrustRAG/runs/x -- CMD...
    python -m scripts.colab_run --local runs/x --mirror DRIVE_DIR --restore-only
"""

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path


def backup_db(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    temporary.unlink(missing_ok=True)
    with closing(sqlite3.connect(source, timeout=60)) as src, closing(sqlite3.connect(temporary)) as dst:
        src.backup(dst)
    os.replace(temporary, target)


def mirror(local, remote):
    """Copy every file under local to remote; databases via consistent snapshots."""
    for path in local.rglob("*"):
        if not path.is_file() or path.name.endswith((".part", "-journal", "-wal", "-shm")):
            continue
        target = remote / path.relative_to(local)
        if path.suffix == ".db":
            backup_db(path, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def restore(local, remote):
    """Bring earlier results back from Drive so the runner can resume them."""
    if not remote.is_dir():
        print(f"No earlier results at {remote}", flush=True)
        return
    for path in remote.rglob("*"):
        if not path.is_file() or path.name.endswith(".part"):
            continue
        target = local / path.relative_to(remote)
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".db":
            backup_db(path, target)
        else:
            shutil.copy2(path, target)
        print(f"Restored {target}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", type=Path, required=True)
    cli.add_argument("--mirror", type=Path, required=True)
    cli.add_argument("--interval", type=float, default=180, help="seconds between Drive snapshots")
    cli.add_argument("--restore-only", action="store_true")
    cli.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    args.local.mkdir(parents=True, exist_ok=True)
    restore(args.local, args.mirror)
    if args.restore_only:
        return 0
    if not command:
        cli.error("give the command after --")

    stop = threading.Event()

    def periodic():
        while not stop.wait(args.interval):
            try:
                mirror(args.local, args.mirror)
            except (OSError, sqlite3.Error) as error:
                print(f"[colab_run] Drive snapshot failed, will retry: {error}", file=sys.stderr, flush=True)

    worker = threading.Thread(target=periodic, daemon=True)
    worker.start()
    try:
        returncode = subprocess.call(command)
    finally:
        stop.set()
        worker.join()
        mirror(args.local, args.mirror)
        print(f"[colab_run] Results mirrored to {args.mirror}", flush=True)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
