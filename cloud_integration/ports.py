"""
TraCI port selection for parallel SUMO runs.

Parallel runs each get their own port. Two things can still go wrong: ports of 49152 and
up are Windows' ephemeral range (other connections grab them), and other programs listen
on some fixed ports (on this machine e.g. 27000 license manager, 27010, 27015, 22350).
If SUMO can't bind its port, TraCI connects to whatever listens there and fails.
free_port() checks the preferred port and steps to another candidate if it's taken.
"""

import socket

LOW, HIGH = 20000, 49000  # below the ephemeral range
STEP = 7919  # prime step, so parallel jobs' fallbacks don't line up


def is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
        try:
            s.bind(("::1", port))
        except OSError:
            return False
    return True


def free_port(preferred: int, attempts: int = 20) -> int:
    """The preferred port if it's free, otherwise the next free candidate"""
    port = preferred
    for _ in range(attempts):
        if LOW <= port < HIGH and is_free(port):
            return port
        port = LOW + (port - LOW + STEP) % (HIGH - LOW)
    raise RuntimeError(f"No free TraCI port found near {preferred}")
