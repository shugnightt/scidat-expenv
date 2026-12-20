"""Execution limits. Do not change wire parameters, generation budgets or scientific eligibility."""
import http.client
from queue import Empty, Queue
import socket
import ssl
import threading
import time

POLICY = "idle60-v1"
LIMIT = 60.0


def effective(config):
    return dict(policy=POLICY, idle_seconds=min(LIMIT, config["timeout_seconds"]),
                retry_seconds=min(LIMIT, config["retry_max_seconds"]),
                reserve_retry_slot=True)


def retry_delay(config, attempt, requested):
    """None means the server requires a longer pause. Do not retry early or sleep through it."""
    if requested is not None and requested > LIMIT:
        return None
    scale = 2 ** min(attempt - 1, 32)
    return max(requested or 0, min(LIMIT, config["retry_max_seconds"], config["retry_initial_seconds"] * scale))


def resolve(host, port, timeout):
    """A slow resolver may finish later, but can never send or authorize a POST."""
    answer = Queue(maxsize=1)

    def lookup():
        try:
            answer.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except Exception as exc:
            answer.put(exc)

    threading.Thread(target=lookup, name="generation-dns", daemon=True).start()
    try:
        result = answer.get(timeout=timeout)
    except Empty:
        raise TimeoutError("DNS time budget exhausted") from None
    if isinstance(result, Exception):
        raise result
    return result


class IdleGuard:
    """One clock through connection and first output, reset by actual stream progress."""

    def __init__(self, config, clock=time.monotonic):
        self.clock = clock
        self.limit = effective(config)["idle_seconds"]
        self.started = clock()
        self.end = self.started + config["stream_deadline_seconds"]
        self.deadline = min(self.started + self.limit, self.end)
        self.finished = threading.Event()
        self.mutex = threading.Lock()
        self.monitor = None
        self.expired = False

    def remaining(self):
        with self.mutex:
            remaining = self.deadline - self.clock()
            if remaining <= 0 or self.expired:
                self.expired = True
                raise TimeoutError("No timely stream progress")
            return remaining

    def progress(self):
        with self.mutex:
            now = self.clock()
            if self.expired or now >= self.deadline:
                self.expired = True
                raise TimeoutError("Late stream data")
            self.deadline = min(now + self.limit, self.end)

    def watch(self, sock):
        def expiry():
            while not self.finished.is_set():
                try:
                    wait = self.remaining()
                except TimeoutError:
                    # Interrupt a blocked read, even if the server only sends keepalives.
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return
                self.finished.wait(wait)

        self.monitor = threading.Thread(target=expiry, name="generation-idle", daemon=True)
        self.monitor.start()

    def close(self):
        self.finished.set()
        if self.monitor is not None:
            self.monitor.join()


class LiveEvents:
    def __init__(self, chunks, guard):
        self.chunks = chunks
        self.guard = guard

    def __iter__(self):
        return iter(self.chunks)


class DirectTLS(http.client.HTTPSConnection):
    """Direct HTTPS with one bounded DNS, TCP and TLS phase. No implicit POST retry."""

    def __init__(self, host, port, context, guard):
        super().__init__(host, port, timeout=guard.limit, context=context)
        self.guard = guard
        self.context = context

    def connect(self):
        # The configured endpoint is a direct HTTPS origin, with no proxy or CONNECT.
        addrs = resolve(self.host, self.port, self.guard.remaining())
        last = OSError("No address found")
        for family, kind, proto, _, addr in addrs:
            try:
                with socket.socket(family, kind, proto) as raw:
                    raw.settimeout(self.guard.remaining())
                    raw.connect(addr)
                    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    raw.settimeout(self.guard.remaining())
                    self.sock = self.context.wrap_socket(raw, server_hostname=self.host)
            except (TimeoutError, ssl.SSLError):
                raise
            except OSError as exc:
                last = exc
                continue
            self.sock.settimeout(self.guard.limit)
            self.guard.watch(self.sock)
            self.guard.remaining()
            return
        raise last
