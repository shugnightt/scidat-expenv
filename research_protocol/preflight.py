"""Verify every render and the resume path before production, without contacting the service."""
from pathlib import Path
import os
import sys
import tempfile

from generation.protocol import PAIR_PATH, request, settings, validate_pair
from generation.records import digest, load, read_record
from pipeline.io import filehash, hexdigest, read, save
from pipeline.iteration import generate, sources_from
from research_protocol.materialize import ARMS, NIGHT, SPECIALIST, PROSPECTIVE, REFRESHED
from research_protocol.extract_plan import EXTRACT
from research_protocol.stage_design import DESIGN, PANEL as REFRESH_PANEL
from research_protocol import edition, serial, workshop
from research_protocol.assignment import FIXED, PANEL as DISCOVERY
from research_protocol.panel import PANEL, PARENT, ensure
from research_protocol.replication import STUDY, PILOT, FRESH


def input_panel(mode):
    """Resolve the reservation exactly once, including new groups with the same writer."""
    if mode in DESIGN or mode in workshop.ARMS:
        return REFRESH_PANEL
    if mode in REFRESHED:
        return REFRESHED[mode][1]
    if mode in PROSPECTIVE:
        return PROSPECTIVE[mode][1]
    if mode in EXTRACT or mode in FIXED or mode in (edition.MODE,serial.MODE):
        return DISCOVERY
    return STUDY if mode in ('replication','replication-control') or mode.endswith('-large') else PANEL


def check(root, mode):
    dataset = input_panel(mode)
    panel = root / 'datasets' / dataset
    panel_meta = read(root / "checks" / (dataset + ".json"))
    ensure(panel_meta['manifest_sha256'] == filehash(panel / "manifest.json"), "Panel changed")
    _, sources = sources_from(panel)
    pair, cfg = load(PAIR_PATH), settings({})
    validate_pair(pair)
    wide = (mode in workshop.ARMS or mode in (edition.MODE,serial.MODE) or mode in DESIGN or mode in REFRESHED or mode in EXTRACT or mode in FIXED or mode in PROSPECTIVE or mode in SPECIALIST or mode in NIGHT
            or mode.startswith(('wide-', 'plain-')) or mode in ('replication','evidence'))
    budget = 65536 if wide else 32768
    deadline = 7200 if wide else 3600
    ensure(cfg["concurrency"] == 20 and cfg["seed"] == 42 and cfg["article_max_completion_tokens"] == budget
           and cfg["stream_deadline_seconds"] == deadline,
           "Model configuration")
    info = dict(panel_sha256=panel_meta["manifest_sha256"], pair=digest(pair),
                mode=mode, seed=cfg["seed"], concurrency=cfg["concurrency"], budget=budget, deadline=deadline)
    with tempfile.TemporaryDirectory(dir=root / 'checks') as tmp:
        out = Path(tmp) / 'trial'

        def run(rows, synthetic):
            return generate(rows, out, cfg, progress=lambda *a, **k: None, synthetic=synthetic)

        if mode in ('frozen','replication-control'):
            os.environ["SCIDAT_FROZEN_RESULT"] = str(root / "vault" / PARENT / "result")
            rows = run(sources, False)
            ensure(rows == run(sources, False) and len(rows) == (260 if dataset==STUDY else 60), "Frozen replay")
            info.update(frozen=len(rows), calls=0)
        else:
            commission = not mode.endswith('rewrite') and mode!='extract-only'
            if mode in workshop.ARMS:
                from research_protocol.workshop_audit import verify_design
                info.update(verify_design(root,mode,sources,cfg,pair,render=True))
            if mode==serial.MODE:
                from research_protocol.serial_audit import verify_design
                info.update(verify_design(root,sources,cfg,pair,render=True))
            if mode==edition.MODE:
                from research_protocol.edition_audit import verify_design
                info.update(verify_design(root, sources, cfg, pair, render=True))
            if mode in DESIGN:
                from research_protocol.stage_trial import preflight
                info.update(preflight(root, mode, sources, cfg, pair))
            if mode in EXTRACT:
                from research_protocol.extract_audit import verify_parent
                info.update(verify_parent(root,mode,sources,pair,cfg))
            if mode in FIXED:
                from research_protocol.fixed_briefs import verify_parent
                info.update(verify_parent(root,mode,sources,pair,cfg))
            if mode in REFRESHED:
                from research_protocol.replenishment import verify_design
                info.update(verify_design(root, mode, sources, cfg, pair, panel_meta))
            if mode in PROSPECTIVE:
                from research_protocol.prospective import verify_design
                info.update(verify_design(root, mode, sources, cfg, pair, panel_meta))
            if mode in SPECIALIST:
                from research_protocol.writer_trial import verify_parent
                info.update(verify_parent(root, mode, sources, pair, cfg, info["panel_sha256"]))
            if mode in NIGHT:
                old = root/'lab/runs'/(FRESH if dataset == STUDY else PILOT)/'result'
                pilot = read_record(old/'generation/snapshot.json')
                ensure(len(sources)==(260 if dataset == STUDY else 60)
                       and filehash(old/'input/manifest.json') == info['panel_sha256']
                       and cfg == dict(pilot['config'], article_sampling=NIGHT[mode])
                       and all(pair[k]==pilot['pair'][k] for k in ('summary','article','delivery','mode')),
                       'Wrong base writer, sources or settings')
                info.update(pilot_snapshot=digest(pilot), fields=NIGHT[mode])
            if mode=="evidence":
                old = root/'lab/runs'/PILOT/'result'
                pilot = read_record(old/'generation/snapshot.json')
                ensure(len(sources)==60 and filehash(old/'input/manifest.json')==info["panel_sha256"]
                       and cfg==pilot["config"] and pair["summary"]!=pilot["pair"]["summary"]
                       and pair["summary"]==read(Path(__file__).with_name("evidence.json"))
                       and all(pair[k]==pilot["pair"][k] for k in ("article","delivery","mode")),
                       "Single intervention must retain V37b writer, panel and settings")
                info.update(pilot_snapshot=digest(pilot),fresh=60)
            if mode=='replication':
                pilot = read_record(root/'lab/runs'/PILOT/'result/generation/snapshot.json')
                ensure(len(sources)==260 and cfg==pilot['config'] and
                       all(pair[k]==pilot['pair'][k] for k in ('summary','article','delivery','mode')),
                       "Changed pilot configuration or prompts")
                ensure(not {s["source_id"] for s in sources}&{d["source_id"] for d in pilot["sources"]},
                       "Pilot overlap")
                info.update(pilot_snapshot=digest(pilot),fresh=260)
            ensure(cfg["reasoning_effort"] == "low"
                   and pair["mode"] == ('commission' if commission else 'rewrite'), "Study mode")
            if commission:
                from generation.runner import summary_length_screening
                for text in ("Content: foo Profile: bar", "**Content**: foo **Profile:** bar",
                             "**Содержание:** тема **Профиль**: форма"):
                    ensure(summary_length_screening("abc " * 18, text)["reason"] is None, "Screening")
                for odd in ("Content: foo", "Content: foo Content: bar Profile: qux",
                            "Profile: bar Content: foo", "Задача: тема. Профиль: обзор."):
                    outcome = summary_length_screening("abc " * 30, odd)
                    ensure((outcome["reason"] is None) == (mode != 'commission'), "Label gate")
                for bad in ("", "content " * 22, "Content: " + "abc " * 15 + " Profile: bar"):
                    ensure(summary_length_screening("abc " * 18, bad)["reason"] is not None, "Bad pass")
            for source in sources:
                summary = "TEST_MATERIAL_FROM_STAGE_1" if commission else None
                if commission:
                    first = request(cfg, pair["summary"], "summary", source)
                    ensure(first["messages"][-1]["content"].endswith(source["text"])
                           and first["reasoning_effort"] == "low"
                           and "max_completion_tokens" not in first, "First stage")
                last = request(cfg, pair["article"], "article", source, summary)
                if mode in DESIGN:
                    # Original V2 has a user-only message and a character-count hint.
                    # The complete independent message check precedes the synthetic replay.
                    ensure(last["max_completion_tokens"]==budget and last["seed"]==42
                           and last["reasoning_effort"]=="low"
                           and summary in last["messages"][-1]["content"]
                           and source["text"] not in last["messages"][-1]["content"],
                           "Unexpected crossed writer input")
                    continue
                if mode in NIGHT:
                    keys = {'temperature','top_p'}
                    ensure(not keys.intersection(first) and
                           {k:last[k] for k in keys.intersection(last)} == NIGHT[mode], 'Sampler leaked')
                form = pair["article"][source["lang"]]
                user = last["messages"][-1]["content"]
                if mode in workshop.ARMS or mode in (edition.MODE,serial.MODE) or mode in REFRESHED or mode in EXTRACT or mode in FIXED or mode in PROSPECTIVE or mode in SPECIALIST or mode in NIGHT or mode.startswith("plain-") or mode in ('replication','evidence'):
                    note = read(Path(__file__).with_name("delivery.json"))[source['lang']]
                    ensure(user.endswith(note if commission or mode in EXTRACT else note + "\n\n---\n" + source['text']),
                           "Missing delivery instruction")
                ensure(last["messages"][0]["content"] == form["system"]
                       and (str(len(source["text"].split())) in user if pair.get("word_hint",True)
                            else user == summary+"\n\n"+note)
                       and (source["text"] in user) == (not commission and mode not in EXTRACT)
                       and (not commission or user.startswith(summary))
                       and last["max_completion_tokens"] == budget and last["seed"] == 42
                       and last['reasoning_effort'] == ('max' if mode.endswith('-max') else 'low'),
                       "Article input")
            sample = [s for lang in ('ru', 'en') for s in [d for d in sources if d["lang"] == lang][:2]]
            rows = run(sample, True)
            ensure(rows == run(sample, True) and all(r['status'] == 'ok' for r in rows), "Replay")
            for source, row in zip(sample, rows):
                path = out / "documents" / hexdigest(source["source_id"].encode())
                ensure((path / "summary").exists() == commission, "Wrong stage inventory")
                article = read_record(path / "article/request.json")
                expected = request(cfg, pair["article"], "article", source,
                                   row["summary"] if commission else None)
                if mode==serial.MODE:
                    opening = read_record(path/"opening/request.json")
                    ensure(opening["payload"]==expected,"Unexpected opening")
                    parts = [read_record(path/k/"attempt-000001.json")["response"]["normalized"]
                             for k in ("opening","article")]
                    expected = request(cfg,pair["continuation"],"article",source,(row["summary"],parts[0]))
                    ensure(row["article"]==" ".join(parts) and row["article_meta"]["boundary"]==len(parts[0])
                           and len(row["article_meta"]["parts"])==2,"Lost writing turn")
                ensure(article["payload"] == expected, "Request drift")
            attempts = list(out.glob("documents/*/*/attempt-*.json"))
            ensure(len(attempts) == 4 * (3 if mode==serial.MODE else 2 if commission else 1), "Attempt count")
            attempts[0].write_text('{"sha256":"bad","record":{}}', encoding="utf-8")
            try:
                run(sample, True)
            except ValueError as exc:
                if "checksum" not in str(exc):
                    raise
            else:
                raise ValueError("Corruption accepted")
            info.update(checked_inputs=len(sources), synthetic_attempts=len(attempts),
                        corrupt_rejected=True, replay=True)
    save(root / "checks" / (ARMS[mode] + "-preflight.json"), info)
    if "invitations" in info:
        info = dict(info, invitations=len(info["invitations"]), control_files=digest(info["control_files"]))
    print("verified", info, flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
