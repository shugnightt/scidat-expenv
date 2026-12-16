"""Install bounded first-admissible delivery in one isolated study checkout.

The immutable request, transport, slot accounting and journal numbering belong
to the existing scheduler. An interrupted or failed HTTP attempt is recorded
but supplies no answer. The six-answer cap survives every session restart.
"""
from pathlib import Path
import shutil
import tempfile

from .materialize import edit


_STAGE = '''        self.complete = None
        self.answers = 0
        self.rejection = None
        self.request_hash = digest(payload)

    def check_answer_budget(self):
        if self.answers >= MAX_REPLAY_ANSWERS and self.complete is None:
            raise RuntimeError(
                f"Replay answer budget exhausted for {self.sid} at {self.name} "
                f"after {self.answers} answers: {self.rejection}")

    def prepare(self, source):'''


_RESTORE = '''            state = row["state"]
            if self.answers >= MAX_REPLAY_ANSWERS:
                raise ValueError(f"Attempt after answer budget exhaustion: {path}")
            if state in ("rejected", "succeeded"):
                response = row["response"]
                issue = delivery_reason(self.name, response, source, summary_length_screening)
                expected = "succeeded" if issue is None else "rejected"
                if state != expected or row.get("reason") != issue:
                    raise ValueError(f"Replay decision mismatch: {path}")
                self.answers += 1
                self.rejection = issue
                if issue is None:
                    self.complete = response
            elif state in ("started", "failed"):
                if ("response" in row or "reason" in row
                        or (state == "failed") != ("error" in row)):
                    raise ValueError(f"Inconsistent transport attempt: {path}")
            else:
                raise ValueError(f"Unknown attempt state: {path}")
            self.previous = i
        self.check_answer_budget()'''


_DELIVERY = '''        self.rejection = delivery_reason(
            self.name, response, session.sources[self.sid], summary_length_screening)
        self.answers += 1
        record = {**attempt, "state": "succeeded", "finished_at": utc(),
                  "duration_seconds": time.monotonic() - start, "response": response}
        if self.rejection is not None:
            record.update(state="rejected", reason=self.rejection)
        with span("generation.attempt.write_success"):
            write_record(path, record)
        return response'''


_DISPATCH = '''        else:
            if job.rejection is None:
                self.accept(job, response)
                return
            job.check_answer_budget()
            if job.tries >= self.config["max_attempts"]:
                raise RuntimeError(
                    f"Replay session attempt budget exhausted for {job.sid} at {job.name}, "
                    f"{job.answers} answers recorded: {job.rejection}")
            self.enqueue(job, retry_delay(self.config, job.tries, None))'''


def install(checkout):
    """Apply after materialization. Reject an unknown runner before writing to it."""
    checkout = Path(checkout).resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    runner = checkout / "generation" / "runner.py"
    quality = runner.with_name("replay_quality.py")
    if (runner.resolve(strict=True) != runner or runner.samefile(root / "generation/runner.py")
            or quality.exists() or quality.is_symlink()):
        raise ValueError("Expected an isolated checkout without replay patches")
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "runner.py"
        shutil.copyfile(runner, target)
        edit(target, 'from .limits import effective, retry_delay',
             '''from .limits import effective, retry_delay
from .replay_quality import reason as delivery_reason''')
        edit(target, 'class Stage:', 'MAX_REPLAY_ANSWERS = 6\n\n\nclass Stage:')
        edit(target, '        self.complete = None\n\n    def prepare(self):', _STAGE)
        edit(target, '            job.prepare()', '            job.prepare(source)')
        edit(target, '''            if row["state"] == "succeeded":
                self.complete = row["response"]
            elif row["state"] not in ("started", "failed"):
                raise ValueError(f"Unknown attempt state: {path}")
            self.previous = i''', _RESTORE)
        edit(target, '        self.tries += 1', '''        self.check_answer_budget()
        if self.complete is not None or digest(self.payload) != self.request_hash:
            raise ValueError("Completed stage or mutated request")
        self.tries += 1''')
        edit(target, '''        with span("generation.attempt.write_success"):
            write_record(path, {**attempt, "state": "succeeded", "finished_at": utc(),
                                "duration_seconds": time.monotonic() - start, "response": response})
        return response''', _DELIVERY)
        edit(target, '        else:\n            self.accept(job, response)', _DISPATCH)
        compile(target.read_text(encoding="utf-8"), str(runner), "exec")
        shutil.copyfile(Path(__file__).with_name("replay_quality.py"), quality)
        shutil.copyfile(target, runner)
