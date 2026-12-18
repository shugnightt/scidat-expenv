"""Probe materialized six-answer and restore path with local fixture journals."""
from pathlib import Path
import tempfile
from generation import runner
from generation.records import write_record


def check():
    count = 0
    for lang,stage in [("ru","opening"),("en","article"),("ru","article"),("en","summary")]:
        sid = "assignment"
        source = dict(source_id=sid,lang=lang,text="Original")
        with tempfile.TemporaryDirectory() as loc:
            def create():
                job = runner.Stage(Path(loc), sid, stage, {}, "check")
                job.opening = "Вступление" if stage=="article" and lang=="ru" else None
                return job
            job = create()
            job.prepare(source)
            for i in range(1,8):
                here = job.path/f"attempt-{i:06d}.json"
                args = dict(stage_sha256=job.key,attempt=i)
                write_record(here, dict(args,state="started"))
                try:
                    create().prepare(source)
                    raise AssertionError("Unresolved retry")
                except ValueError as exc:
                    assert "Unresolved" in str(exc)
                if i==3:
                    write_record(here,dict(args,state="failed",error={"retryable":True}))
                else:
                    v = dict(raw="",normalized="",meta=dict(finish_reason="length",status="incomplete"))
                    write_record(here,dict(args,state="rejected",reason=stage+"_length_limit_no_text",response=v))
                job = create()
                job.prepare(source)
                row = dict(source_id=sid,lang=lang,article="",article_meta={"status":"not_generated"})
                ses = object.__new__(runner.Session)
                ses.rows,ses.done = {sid:row},0
                assert job.answers == i-int(i>=3) and job.previous == i
                assert ses.close_rejected(job)==(i==7)
                assert ses.done==int(i==7)
                if i==7:
                    assert runner.choices18_complete([source],[row])
                    assert row["reason"].startswith("delivery_exhausted_"+stage+"_6_")
                    try:
                        job.check_answer_budget()
                        raise AssertionError("Seventh answer permitted")
                    except RuntimeError:
                        pass
                count += 1
    print("Validated",count,"restore cases, mixed transport failure, all four routes, no requests")


if __name__ == "__main__":
    check()
