from contextlib import contextmanager
import json
import socket
import threading
import time
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

from generation.limits import DirectTLS, IdleGuard, LiveEvents, effective, resolve, retry_delay
from generation.protocol import settings
from generation.runner import Counters, Session
from generation.transport import consume, Redup, RequestFailure


class TransportLimits(unittest.TestCase):
    def test_one_minute_limit_and_rate_hint(self):
        cfg = settings({})
        self.assertEqual(effective(cfg)["idle_seconds"],60)
        self.assertEqual([retry_delay(cfg,i,None) for i in range(1,8)],[2,4,8,16,32,60,60])
        self.assertEqual(retry_delay(cfg,1,55),55)
        self.assertIsNone(retry_delay(cfg,1,63))

    def test_slot_not_lost_to_existing_backlog(self):
        s = Session([], Path("."), settings({}), {"pair":{},"synthetic":True}, None, None)
        fresh = SimpleNamespace(tries=0)
        failed = SimpleNamespace(tries=1)
        with patch("generation.runner.time.monotonic",return_value=1):
            s.enqueue(fresh)
            s.active = dict.fromkeys(range(19))
            s.enqueue(failed,2)
            self.assertIsNone(s.ready(1.5))
            self.assertIs(s.ready(3),failed)
            s.active[19] = failed
            self.assertIsNone(s.ready(3))
            del s.active[19]
            self.assertIs(s.ready(4),fresh)
            s.active.pop(18)
            s.enqueue(failed,2)
            s.enqueue(fresh)
            self.assertIs(s.ready(2),fresh)
            self.assertIs(s.ready(3),failed)

    def test_no_extension_for_heartbeat_and_no_storage_of_reasoning(self):
        now = [0]
        cfg = settings({})
        guard = IdleGuard(cfg,lambda:now[0])

        @contextmanager
        def stream(*args):
            def messages():
                for field in ("reasoning_content","content"):
                    now[0] += 59
                    yield json.dumps({"choices":[{"delta":{field:field}}]})
                yield "[DONE]"
            yield LiveEvents(messages(),guard)

        result = consume(SimpleNamespace(open=stream),{},{},"article",Counters(),threading.Event(),3600)
        self.assertEqual(result["raw"],"content")
        self.assertNotIn("reasoning_content",str(result))
        self.assertEqual(guard.remaining(),60)
        now[0] = 160
        self.assertEqual(guard.remaining(),18)
        now[0] += 18
        with self.assertRaises(TimeoutError):
            guard.progress()

    def test_deadline_and_late_resolver(self):
        now = [0]
        g = IdleGuard(settings({"stream_deadline_seconds":75}),lambda:now[0])
        now[0] = 50
        g.progress()
        self.assertEqual(g.remaining(),25)
        ready,release = threading.Event(),threading.Event()

        def slow(*args,**kwargs):
            ready.set()
            release.wait(5)
            return []

        with patch("generation.limits.socket.getaddrinfo",side_effect=slow):
            try:
                with self.assertRaises(TimeoutError):
                    resolve("unused",443,0.12)
                self.assertTrue(ready.is_set())
            finally:
                release.set()

    def test_clock_wakes_blocked_socket(self):
        g = IdleGuard(settings({"timeout_seconds":0.18}))
        one,two = socket.socketpair()
        with one,two:
            one.settimeout(3)
            g.watch(one)
            try:
                self.assertEqual(one.recv(1),b"")
                self.assertTrue(g.expired)
            finally:
                g.close()
            self.assertFalse(g.monitor.is_alive())

    def test_sse_transport_local_only(self):
        # Offline socket pair. The server sends a partial visible answer then empty events only.
        cfg = settings({"timeout_seconds":0.35})
        api = Redup(cfg,"dummy")
        one,two = socket.socketpair()
        sent = threading.Event()

        def fake_connect(self):
            self.sock = one
            one.settimeout(3)
            self.guard.watch(one)

        def server():
            with two:
                two.settimeout(2)
                two.recv(4096)
                two.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                            b"Connection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
                sent.set()
                for _ in range(70):
                    try:
                        two.sendall(b": keepalive\n\ndata: {\"choices\":[{\"delta\":{}}]}\n\n")
                    except OSError:
                        break
                    time.sleep(0.02)

        counts = Counters()
        with patch.object(DirectTLS,"connect",fake_connect):
            t = threading.Thread(target=server)
            t.start()
            try:
                with self.assertRaises(RequestFailure) as err:
                    consume(api,{},{},"summary",counts,threading.Event(),7200)
                self.assertTrue(sent.is_set())
                self.assertEqual(err.exception.info["kind"],"stream_idle")
                self.assertEqual(err.exception.partial,"ok")
                self.assertTrue(err.exception.info["retryable"])
                self.assertEqual(counts.view()["active_requests"],0)
            finally:
                t.join()
                one.close()
