"""Linux-only synthetic concurrency tests. Never touch production addresses or a model."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import errno
import importlib.util
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch
import uuid

# The same test can also run from an isolated two-file patch directory.
_FILE = Path(__file__).resolve().parents[1] / "generation" / "slots.py"
_SPEC = importlib.util.spec_from_file_location("scidat_slots", _FILE)
slots = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(slots)


def _test_address(nonce):
    return b"\0scidat.test.slots." + uuid.UUID(nonce).hex.encode("ascii")


def _worker(nonce):
    """Report each claim while holding it until the test parent releases all."""
    def emit(message):
        os.write(sys.stdout.fileno(), (message + "\n").encode("ascii"))

    def claim(i):
        with slots.request_slot(stop) as index:
            emit(f"claim {index}")
            if not release.wait(25):
                raise TimeoutError("test release was not sent")
            if i % 2:
                raise ArithmeticError("synthetic transport exception")

    stop, release = threading.Event(), threading.Event()
    inherited = int(os.environ[slots.OWNER_FD])
    with patch.object(slots, "_owner_address", return_value=_test_address(nonce)):
        with slots.production_lock() as owner:
            if slots.OWNER_FD in os.environ or owner.fileno() != inherited or owner.get_inheritable():
                raise RuntimeError("owner descriptor incorrectly adopted")
            emit("ready")
            if sys.stdin.readline().strip() != "go":
                raise RuntimeError("missing start")
            with ThreadPoolExecutor(max_workers=10) as pool:
                tasks = [pool.submit(claim, i) for i in range(10)]
                try:
                    if sys.stdin.readline().strip() != "release":
                        raise RuntimeError("missing release")
                finally:
                    release.set()
                failures = 0
                for task in tasks:
                    try:
                        task.result(timeout=5)
                    except ArithmeticError:
                        failures += 1
                if failures != 5:
                    raise RuntimeError("synthetic transport failures lost")
        try:
            os.fstat(inherited)
        except OSError as exc:
            if exc.errno != errno.EBADF:
                raise
        else:
            raise RuntimeError("leaked owner descriptor")
    emit("done")


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux abstract UNIX sockets required")
class SharedSlots(unittest.TestCase):
    def setUp(self):
        self.nonce = uuid.uuid4().hex
        self.address = _test_address(self.nonce)
        owner = patch.object(slots, "_owner_address", return_value=self.address)
        owner.start()
        self.addCleanup(owner.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(slots.OWNER_FD, None)

    def test_owner_excludes_previous_workers_and_other_dispatchers(self):
        with slots.dispatcher() as owner:
            self.assertEqual(owner.getsockname(), self.address)
            for lock in (slots.dispatcher, slots.production_lock):
                with self.assertRaises(RuntimeError), lock():
                    self.fail("duplicate dispatcher")
        with socket.socket(socket.AF_UNIX) as legacy:
            legacy.bind(self.address)
            with self.assertRaises(RuntimeError), slots.dispatcher():
                self.fail("legacy overlap")
        with slots.production_lock() as standalone:
            self.assertEqual(standalone.getsockname(), self.address)

    def test_invalid_fds_fail_closed_and_never_steal_another_resource(self):
        with ExitStack() as stack:
            read_end, write_end = os.pipe()
            stack.callback(os.close, read_end)
            stack.callback(os.close, write_end)
            wrong = stack.enter_context(socket.socket(socket.AF_UNIX))
            wrong.bind(self.address + b".other")
            datagram = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            datagram.bind(self.address)
            for value in ("", "3x", "0", "-1", "9999999999", str(read_end), str(wrong.fileno()),
                          str(datagram.fileno())):
                with self.subTest(fd=value):
                    os.environ[slots.OWNER_FD] = value
                    with self.assertRaises(RuntimeError), slots.production_lock():
                        self.fail("invalid owner accepted")
                    self.assertNotIn(slots.OWNER_FD, os.environ)
            self.assertEqual(wrong.getsockname(), self.address + b".other")
            self.assertEqual(datagram.getsockname(), self.address)
            os.fstat(read_end)

    def test_errors_and_cancellation_release_all_addresses(self):
        stop = threading.Event()
        with self.assertRaisesRegex(OSError, "transport"), slots.request_slot(stop):
            raise OSError("transport")
        stop.set()
        with self.assertRaises(slots.SlotCancelled), slots.request_slot(stop):
            self.fail("dispatched after cancellation")
        self._assert_reusable()

    def _assert_reusable(self):
        with ExitStack() as stack:
            owner = stack.enter_context(slots.dispatcher())
            self.assertEqual(owner.getsockname(), self.address)
            for index in range(20):
                token = stack.enter_context(socket.socket(socket.AF_UNIX))
                token.bind(slots._slot_address(index))

    def test_three_processes_share_twenty_slots(self):
        messages = queue.Queue()

        def read(child):
            for line in child.stdout:
                messages.put(line.strip())
            messages.put("exit")

        def send(children, command):
            for child in children:
                child.stdin.write(command + "\n")
                child.stdin.flush()

        def blocked():
            with slots.request_slot(stop):
                raise AssertionError("twenty-first request allowed")

        with slots.dispatcher() as owner, ExitStack() as stack:
            children = []
            for _ in range(3):
                child = stack.enter_context(subprocess.Popen(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--slot-worker", self.nonce],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                    pass_fds=(owner.fileno(),),
                    env={**os.environ, slots.OWNER_FD: str(owner.fileno())},
                ))
                stack.callback(child.kill)
                children.append(child)
                threading.Thread(target=read, args=(child,), daemon=True).start()
            for _ in children:
                self.assertEqual(messages.get(timeout=15), "ready")
            send(children, "go")
            held = [messages.get(timeout=15) for _ in range(20)]
            self.assertCountEqual(held, [f"claim {i}" for i in range(20)])
            # All twenty remain held until the release command. None of the
            # competing requests may enter, even in the dispatcher's process.
            with self.assertRaises(queue.Empty):
                messages.get(timeout=.25)
            for i in range(20):
                with socket.socket(socket.AF_UNIX) as probe:
                    with self.assertRaises(OSError) as exc:
                        probe.bind(slots._slot_address(i))
                    self.assertEqual(exc.exception.errno, errno.EADDRINUSE)
            stop = threading.Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(blocked)
                try:
                    with self.assertRaises(TimeoutError):
                        future.result(timeout=.2)
                finally:
                    stop.set()
                with self.assertRaises(slots.SlotCancelled):
                    future.result(timeout=2)
            send(children, "release")
            remaining = []
            while remaining.count("exit") < len(children):
                remaining.append(messages.get(timeout=10))
            self.assertEqual(sum(m.startswith("claim ") for m in remaining), 10)
            self.assertEqual(remaining.count("done"), len(children))
            for child in children:
                self.assertEqual(child.wait(timeout=5), 0)
            self.assertEqual(owner.getsockname(), self.address)
        self._assert_reusable()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--slot-worker":
        _worker(sys.argv[2])
    else:
        unittest.main()
