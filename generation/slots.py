"""Linux account-wide ownership and per-request slots for overlapping batches.

The dispatcher passes its bound socket through pass_fds=(owner.fileno(),)
and SCIDAT_OWNER_FD. A worker consumes that descriptor once. Abstract UNIX
addresses are released by the kernel on close, including process death.
All participants must share the same UID and Linux network namespace.
"""
from contextlib import contextmanager
import errno
import os
import socket
import stat
import sys
import threading

OWNER_FD = "SCIDAT_OWNER_FD"
LIMIT = 20
_POLL_SECONDS = 0.1


class SlotCancelled(RuntimeError):
    """The session stopped before this call acquired its transport slot."""


def _owner_address():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Shared generation slots require Linux abstract UNIX sockets")
    return b"\0scidat.generation." + str(os.getuid()).encode("ascii")


def _slot_address(index):
    return _owner_address() + b".slot." + str(index).encode("ascii")


@contextmanager
def dispatcher():
    """Exclude any other dispatcher, including older single-cohort workers."""
    address = _owner_address()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as owner:
        try:
            owner.bind(address)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            raise RuntimeError("The generation quota is already owned by another dispatcher") from exc
        yield owner


def _inherited_owner(value):
    """Adopt only a bound AF_UNIX stream of this UID. Never close an unrelated FD."""
    address = _owner_address()
    error = f"Invalid or unrelated inherited generator socket in {OWNER_FD}"
    if not value.isascii() or not value.isdecimal() or len(value) > 10:
        raise RuntimeError(error)
    fd = int(value)
    try:
        if fd < 3 or str(fd) != value or not stat.S_ISSOCK(os.fstat(fd).st_mode):
            raise RuntimeError(error)
        owner = socket.socket(fileno=fd)
    except (OSError, OverflowError) as exc:
        raise RuntimeError(error) from exc
    try:
        if (owner.family != socket.AF_UNIX or owner.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM
                or owner.getsockname() != address):
            raise RuntimeError(error)
        owner.set_inheritable(False)
        return owner
    except BaseException:
        owner.detach()
        raise


@contextmanager
def production_lock():
    """A standalone run acquires ownership. A dispatched run must prove it."""
    if OWNER_FD not in os.environ:
        with dispatcher() as owner:
            yield owner
        return
    # An invalid supplied descriptor must never silently fall back to standalone mode.
    with _inherited_owner(os.environ.pop(OWNER_FD)) as owner:
        yield owner


@contextmanager
def request_slot(stop: threading.Event):
    """Hold one distinct address for the entire real request, including errors.

    Acquire before journalling a start. Cancellation while waiting is not an
    attempt and must never consume the answer or transport budget.
    """
    first = (os.getpid() + threading.get_native_id()) % LIMIT
    while not stop.is_set():
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as token:
            for offset in range(LIMIT):
                index = (first + offset) % LIMIT
                try:
                    token.bind(_slot_address(index))
                except OSError as exc:
                    if exc.errno != errno.EADDRINUSE:
                        raise
                    continue
                if stop.is_set():
                    raise SlotCancelled("Stopped before dispatch")
                yield index
                return
        stop.wait(_POLL_SECONDS)
    raise SlotCancelled("Stopped while waiting for a generation slot")
