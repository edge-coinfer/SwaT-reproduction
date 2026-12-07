"""Arm a separate system-Python watchdog before starting a GPU job in this session."""

import os
import subprocess
import sys
import time
from pathlib import Path

from booking_process_guard import identity


def main():
    end, guard_log, *command = sys.argv[1:]
    sid = os.getpid()
    if sid != os.getsid(0) or not command or time.time() >= float(end) - 180:
        return 75
    ticks = identity(sid)[2]
    with open(guard_log, "ab") as log:
        subprocess.Popen(
            [sys.executable, Path(__file__).with_name("booking_process_guard.py"), str(sid), str(ticks), end],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, close_fds=True,
        )
    os.execv(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
