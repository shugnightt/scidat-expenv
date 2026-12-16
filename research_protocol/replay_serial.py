"""Fresh V57 replay. Both author turns use the shared scheduler and its journal."""
from pathlib import Path
import shutil
import tempfile

from generation.records import digest
from . import serial
from .materialize import edit


PAIR_ID = "replay16-v57-80-v1"
HISTORICAL_SHA = "70a14aa5d4d6b67beedfe91e3d1ef0420bdeb37af83634cbb67c088f1885d652"


def _arm():
    pair = serial.proposal()
    if digest(pair) != HISTORICAL_SHA:
        raise ValueError("Unexpected V57 template source")
    # Keep the original three message forms and assembly rule. No historical
    # parent or discovery panel is part of the fresh run.
    keys = ("mode", "process", "join", "summary", "article", "continuation", "delivery")
    return dict({k: pair[k] for k in keys}, first="low", writer="low",
                kind="summary", extra="serial",
                note="V57 messages. Fresh brief, then opening and continuation on the same brief. "
                     "Join both normalized replies with one space.")


ARMS = {"v57": _arm()}
ALIASES = {}
PAIR_SHA = digest(dict(ARMS["v57"], id=PAIR_ID, key="v57"))


# Run the same decision on arrival and when restoring any journal entry.
# Both pieces are reader-facing. Check their one-space join too, in case
# formatting starts in the opening and finishes in the continuation.
_REASON = '''

def serial_reason(stage, response, source, screen, opening):
    from .replay_quality import reason
    issue = reason(stage, response, source, screen)
    if issue is not None or stage != "article":
        return issue
    check(bool(opening), "Continuation without an opening")
    article = opening + " " + response["normalized"]
    combined = dict(response, raw=article, normalized=article)
    return reason("article", combined, source, None)
'''


def _patch_runner(runner):
    edit(runner, "from .replay_quality import reason as delivery_reason",
         "from .study_render import serial_reason as delivery_reason, payload_for, accept_piece")
    edit(runner, '        summary = self.rows[sid].get("summary") if stage == "article" else None\n', "")
    edit(runner, "            payload = request(self.config, self.pair[stage], stage, source, summary)",
         "            payload = payload_for(request, self.config, self.pair, stage, source, self.rows[sid])")
    edit(runner, "            job.prepare(source)",
         '            job.opening = self.rows[sid].get("opening")\n            job.prepare(source)')
    for caller in ("source", "session.sources[self.sid]"):
        old = f"self.name, response, {caller}, summary_length_screening)"
        edit(runner, old, old[:-1] + ", self.opening)")
    edit(runner, "    def accept(self, job, response):", '''    def accept(self, job, response):
        if job.name in ("opening", "article"):
            return accept_piece(self, job, response)''')
    edit(runner, '                self.stage(job.sid, "article")',
         '                self.stage(job.sid, "opening")')


def install(checkout):
    """After wide-low without inheritance, isolate_screening, discovery_order and replay_retry."""
    checkout = Path(checkout).resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    gen = checkout / "generation"
    runner = gen / "runner.py"
    renderer = gen / "study_render.py"
    segment = checkout / "pipeline/segment_source.py"
    files = (runner, renderer, segment)
    for path in files:
        if path.resolve(strict=True) != path or path.samefile(root / "generation/runner.py"):
            raise ValueError("Expected an isolated study checkout")
    if (segment.samefile(root / "pipeline/segment_source.py")
            or renderer.samefile(Path(__file__).with_name("serial_render.py"))
            or (gen / "study_inherit.py").exists()
            or not (gen / "study_screening.py").is_file()
            or not (gen / "replay_quality.py").is_file()):
        raise ValueError("Expected a fresh study checkout with replay retries installed")
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for src, dst in zip((runner, Path(__file__).with_name("serial_render.py"), segment), files):
            shutil.copyfile(src, tmp / dst.name)
        _patch_runner(tmp / runner.name)
        target = tmp / renderer.name
        edit(target, 'pair["id"]=="scidat-iter057-serial120-v1"', f'digest(pair)=="{PAIR_SHA}"')
        with target.open("a", encoding="utf-8") as stream:
            stream.write(_REASON)
        edit(tmp / segment.name, '        for key in ("summary_meta", "article_meta"):',
             '''        from generation.study_render import verify_delivery
        verify_delivery(parent, article)
        for key in ("summary_meta", "article_meta"):''')
        for path in files:
            compile((tmp / path.name).read_text(encoding="utf-8"), str(path), "exec")
        for path in files:
            shutil.copyfile(tmp / path.name, path)
