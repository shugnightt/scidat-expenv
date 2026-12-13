"""Verify provider acceptance of a wider completion budget with one non-corpus request."""
import os
from pathlib import Path
import threading
import time

import run
from generation.protocol import settings
from generation.runner import Counters, Redup, RequestFailure, consume
from pipeline.io import save
from pipeline.iteration import production_lock


def main():
    cfg = settings({})
    cap = cfg["article_max_completion_tokens"]
    if cap != 65536 or cfg.get("article_reasoning_effort") != "max":
        raise ValueError("Run from the wide-max checkout")
    run.runtime_environment(True)
    key = os.environ["LLM_API_KEY"]
    body = dict(model=cfg["model"], seed=cfg["seed"], stream=True,
                messages=[dict(role="user", content="Return the sum of 2 and 3. Use one digit only.")],
                stream_options={"include_usage": True}, reasoning_effort="max",
                max_completion_tokens=cap, chat_template_kwargs={"thinking": True})
    result = Path(os.environ["REC"]) / "checks" / "budget-65536-acceptance.json"
    if result.exists():
        raise ValueError("Already checked")
    counters = Counters()
    with production_lock():
        start = time.monotonic()
        try:
            answer = consume(Redup(cfg, key), body, {}, 'article', counters, threading.Event(), 180)
        except RequestFailure as exc:
            print("Probe failed", exc.info["kind"], exc.info["http_status"], flush=True)
            raise
        meta = answer["meta"]
        if meta["finish_reason"] != 'stop' or not answer["raw"].strip():
            raise ValueError("Incomplete acceptance response")
        audit = dict(configured_model=cfg["model"], returned_model=meta["model"], seed=body['seed'],
                     cap=cap, elapsed=time.monotonic()-start, completion=meta["finish_reason"],
                     expected_answer=answer["raw"].strip() == "5", tokens=(meta['usage'] or {}).get('completion_tokens'))
        save(result, audit)
        print("Budget accepted for a short request. Effective long-output limit unknown.", audit)


if __name__ == "__main__":
    main()
