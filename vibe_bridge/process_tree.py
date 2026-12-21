"""Own and terminate a spawned ``vibe-acp`` child and every descendant as one process group."""

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any


def no_window_kwargs() -> dict[str, Any]:
    """``Popen``/``run`` kwargs that suppress a flashing console window on Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def own_process_group() -> dict[str, Any]:
    """``Popen`` kwargs that place the child (and any helpers it spawns) in a killable group."""
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags}
    # Own session/process group: Ctrl-C in Hermes' terminal must not kill the shared child mid-request,
    # and signalling the group later cleans up ``vibe-background`` helpers too.
    return {"start_new_session": True}


def unreaped(process: subprocess.Popen[Any], *, block: bool = False) -> bool:
    """Whether ``process`` is still unreaped (exited or not), observed without reaping it.

    While the leader is unreaped its PID/PGID cannot be recycled, so signalling the group is safe
    even after a launcher exited and left descendants behind. Once reaped (by us or by a host-wide
    ``waitpid(-1)`` reaper), the PID no longer proves ownership and the caller does nothing.
    ``os.waitid`` is missing on macOS before Python 3.13; there ``poll() is None`` is used.
    """
    if not hasattr(os, "waitid"):
        return process.poll() is None
    try:
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | (0 if block else os.WNOHANG))
    except ChildProcessError:
        return False
    return True


def kill_process_tree(process: subprocess.Popen[Any]) -> None:
    """Force-kill ``process`` and every descendant in its process group."""
    if os.name == "nt":
        if process.poll() is not None:
            return
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
                **no_window_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            try:
                process.kill()
            except OSError:
                pass
        return
    if not unreaped(process):
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # ESRCH: already gone. EPERM: macOS answers killpg with EPERM once the group leader is a zombie.
        pass
