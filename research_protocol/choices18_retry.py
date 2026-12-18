"""Isolate a six-rejection delivery failure in the new Choices18 checkout only.

Install after replay_build.configure. Requests, admission decisions, transport
budgets, worker locks and evidence files remain those of the replay scheduler.
"""
from pathlib import Path
import shutil
import tempfile

from research_protocol.materialize import edit


_CLOSE = '''    def close_rejected(self, job):
        # Also called on restore, after revalidating *every* recorded answer.
        if job.complete is not None or job.answers < MAX_REPLAY_ANSWERS:
            return False
        row = self.rows[job.sid]
        if (job.answers != MAX_REPLAY_ANSWERS or not job.rejection or "status" in row
                or row["article"] or job.name not in ("summary", "opening", "article")):
            raise ValueError("Invalid terminal replay state")
        row.update(status="excluded", reason=f"delivery_exhausted_{job.name}_6_{job.rejection}")
        self.done += 1
        return True

'''

_CHECK = '''def choices18_complete(sources, generated):
    """Every original has exactly one accepted article or one documented loss."""
    expected = {s["source_id"]: s["lang"] for s in sources}
    if len(expected) != len(sources) or len(generated) != len(sources):
        return False
    for row in generated:
        if expected.pop(row["source_id"], None) != row["lang"]:
            return False
        if row["status"] == "ok" and row["article"].strip() and row["reason"] is None:
            continue
        reason = row["reason"]
        if (row["status"] != "excluded" or row["article"]
                or row["article_meta"]["status"] != "not_generated"
                or not isinstance(reason, str) or not any(
                    reason.startswith(prefix) and len(reason) > len(prefix)
                    for prefix in ("delivery_exhausted_summary_6_", "delivery_exhausted_opening_6_",
                                   "delivery_exhausted_article_6_"))):
            return False
    return not expected


'''


def install(checkout):
    """Patch a fresh, isolated checkout. Validate both targets before publishing."""
    checkout = Path(checkout).resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    paths = (checkout / "generation/runner.py", checkout / "pipeline/iteration.py")
    for path in paths:
        if (path.resolve(strict=True) != path or path.stat().st_nlink != 1
                or path.samefile(root / path.relative_to(checkout))):
            raise ValueError("Expected an isolated checkout")
    with tempfile.TemporaryDirectory() as temp:
        runner, iteration = (Path(temp) / p.name for p in paths)
        for path in paths:
            shutil.copyfile(path, Path(temp) / path.name)
        code = runner.read_text(encoding="utf-8")
        if code.count("MAX_REPLAY_ANSWERS = 6\n") != 1:
            raise ValueError("Expected the six-answer replay policy")
        # Never turn an uncertain transport outcome into a fresh opportunity.
        edit(runner, '            elif state in ("started", "failed"):',
             '''            elif state == "started":
                raise ValueError(f"Unresolved transport attempt: {path}")
            elif state == "failed":''')
        # Keep Stage.run's hard stop against sending a seventh request for an
        # exhausted stage. Session closes the document before it can be queued.
        edit(runner, '            self.previous = i\n        self.check_answer_budget()',
             '            self.previous = i')
        edit(runner, '            job.prepare(source)',
             '            job.prepare(source)\n        if self.close_rejected(job):\n            return')
        edit(runner, '            job.check_answer_budget()',
             '            if self.close_rejected(job):\n                return')
        edit(runner, '    def accept(self, job, response):',
             _CLOSE + '    def accept(self, job, response):')
        edit(runner, "class Stage:", _CHECK + "class Stage:")
        edit(iteration, "from generation.runner import generate",
             "from generation.runner import generate, choices18_complete")
        edit(iteration, 'any(r["status"] != "ok" for r in generated)',
             'not choices18_complete(sources, generated)')
        for path in paths:
            compile((Path(temp) / path.name).read_text(encoding="utf-8"), str(path), "exec")
        for path in paths:
            shutil.copyfile(Path(temp) / path.name, path)
