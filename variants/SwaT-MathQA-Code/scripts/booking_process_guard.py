"""Enforce the end of a GPU slot on one explicitly registered local job session."""

import argparse
import json
import os
import signal
import time
from pathlib import Path


def identity(pid):
    try:
        path = Path(f"/proc/{pid}")
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        return path.stat().st_uid, int(fields[3]), int(fields[19]), fields[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def members(sid, start):
    leader = identity(sid)
    if leader and (leader[0] != os.getuid() or leader[1] != sid or leader[2] != start):
        return []
    group = []
    for path in Path("/proc").glob("[0-9]*"):
        pid = int(path.name)
        state = identity(pid)
        if state and state[0] == os.getuid() and state[1] == sid and state[2] >= start and state[3] != "Z":
            group.append((pid, state[2]))
    return group


def signal_members(sid, start, sig):
    for pid, expected in members(sid, start):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            state = identity(pid)
            if state and state[:3] == (os.getuid(), sid, expected):
                signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sid", type=int)
    p.add_argument("start_ticks", type=int)
    p.add_argument("end_epoch", type=float)
    args = p.parse_args()
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Use the system /usr/bin/python3 with Linux pidfd support")
    announced = set()
    while members(args.sid, args.start_ticks):
        remain = args.end_epoch - time.time()
        sig = signal.SIGKILL if remain <= 45 else signal.SIGTERM if remain <= 75 else None
        if sig:
            if sig not in announced:
                print(json.dumps({"signal": sig.name, "session": args.sid, "time": time.time()}), flush=True)
                announced.add(sig)
            signal_members(args.sid, args.start_ticks, sig)
        time.sleep(1 if sig else min(15, max(.2, remain-75)))


if __name__ == "__main__":
    main()
