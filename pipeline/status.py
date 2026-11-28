from datetime import datetime, timezone
import os
import threading
import time

from .io import canonical, hexdigest, read, save


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def store_session(path, row):
    save(path, {"session": row, "sha256": hexdigest(canonical(row))})


def restore(directory, detected_at):
    """The caller owns the run lock, so unfinished previous processes have stopped."""
    rows = []
    folder = directory / "timing"
    for number, path in enumerate(sorted(folder.glob("session-*.json")), 1):
        record = read(path)
        row = record["session"]
        if (row["session"] != number or path.name != f"session-{number:06d}.json"
                or hexdigest(canonical(row)) != record["sha256"]):
            raise ValueError(f"Повреждена история запуска {path.name}")
        if row["status"] == "running":
            row.update(status="interrupted", interruption_detected_at=detected_at,
                       active_time_is_lower_bound=True)
            store_session(path, row)
        rows.append(row)
    # An old status file contains wall timestamps but no trustworthy monotonic timer.
    if not rows and (directory / "status.json").is_file():
        old = read(directory / "status.json")
        status = old["status"]
        row = dict(session=1, started_at=old["started_at"], observed_until=old["updated_at"],
                   ended_at=old["updated_at"] if status in ("complete", "failed") else None,
                   status="interrupted" if status == "running" else status, reason=old.get("reason"),
                   active_seconds_observed=0.0, active_time_is_lower_bound=True, stages=[],
                   clock_source="legacy_status_only")
        rows.append(row)
        store_session(folder / "session-000001.json", row)
    return rows


class Status:
    def __init__(self, directory):
        self.directory = directory
        self.mutex = threading.Lock()
        self.stop_event = threading.Event()
        self.last_write = self.last_log = 0
        self.started = time.monotonic()
        self.state = dict(status="running", pid=os.getpid(), stage="starting", done=0, total=0,
                          started_at=utc(), reason=None, counters={})
        self.stage = "starting"
        self.stage_start = self.started
        self.stage_wall_start = self.state["started_at"]
        self.closed_stages = []
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)

    def __enter__(self):
        self.previous = restore(self.directory, self.state["started_at"])
        self.number = len(self.previous) + 1
        self.state["session"] = self.number
        self.path = self.directory / "timing" / f"session-{self.number:06d}.json"
        self.flush(True)
        self.thread.start()
        return self

    def __exit__(self, typ, error, tb):
        self.stop_event.set()
        self.thread.join()
        self.state["status"] = "failed" if typ is not None else "complete"
        if typ is not None:
            message = str(error) or typ.__name__
            key = os.environ.get("LLM_API_KEY")
            self.state["reason"] = (message.replace(key, "[redacted]") if key else message)[:1000]
        self.flush(True)

    def segment(self, now, stamp, closed):
        return dict(stage=self.stage, started_at=self.stage_wall_start, observed_until=stamp,
                    seconds=now-self.stage_start, closed=closed)

    def current_session(self, now, stamp):
        ended = self.state["status"] != "running"
        return dict(session=self.number, started_at=self.state["started_at"], observed_until=stamp,
                    ended_at=stamp if ended else None, status=self.state["status"], reason=self.state["reason"],
                    active_seconds_observed=now-self.started, active_time_is_lower_bound=False,
                    stages=[*self.closed_stages, self.segment(now, stamp, ended)], clock_source="monotonic")

    def timeline(self, boundary):
        with self.mutex:
            now, stamp = time.monotonic(), utc()
            current = self.current_session(now, stamp)
            # Persist the watermark used in the ZIP/receipt even if the worker dies immediately after.
            store_session(self.path, current)
            sessions = [*self.previous, current]
            seconds = {}
            for row in sessions:
                for segment in row["stages"]:
                    name = segment["stage"]
                    seconds[name] = seconds.get(name, 0.0) + segment["seconds"]
            first = sessions[0]["started_at"]
            wall = (datetime.fromisoformat(stamp) - datetime.fromisoformat(first)).total_seconds()
            return dict(schema_version=2, boundary=boundary, started_at=first, observed_until=stamp,
                        session_started_at=current["started_at"], session_count=len(sessions),
                        calendar_elapsed_seconds=wall if wall >= 0 else None,
                        active_seconds_observed=sum(s["active_seconds_observed"] for s in sessions),
                        active_time_is_lower_bound=any(s["active_time_is_lower_bound"] for s in sessions),
                        stage_seconds=seconds, sessions=sessions)

    def heartbeat(self):
        while not self.stop_event.wait(30):
            with self.mutex:
                self.flush()

    def flush(self, force=False):
        now = time.monotonic()
        if force or now - self.last_write >= 2:
            self.state["updated_at"] = utc()
            store_session(self.path, self.current_session(now, self.state["updated_at"]))
            save(self.directory / "status.json", self.state)
            self.last_write = now
        if force or now - self.last_log >= 60:
            with (self.directory / "progress.log").open("ab") as f:
                f.write(canonical(self.state) + b"\n")
            self.last_log = now

    def progress(self, stage, done=0, total=0, **detail):
        with self.mutex:
            changed = stage != self.stage
            if changed:
                now, stamp = time.monotonic(), utc()
                self.closed_stages.append(self.segment(now, stamp, True))
                self.stage_start, self.stage_wall_start = now, stamp
                self.stage = stage
            self.state.update(stage=stage, done=done, total=total, counters=detail)
            self.flush(changed)
