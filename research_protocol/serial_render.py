"""Private renderer and two-piece assembly for the serial writing condition."""
from string import Formatter

from generation.records import digest
from pipeline.io import hexdigest


def check(ok,why):
    if not ok:
        raise ValueError(why)


def validate_pair(pair):
    check(pair["id"]=="scidat-iter057-serial120-v1" and pair["process"]=="serial" and
          pair["mode"]=="commission" and pair["join"]=="one-space","Serial arm")
    for stage,required in (("summary",["text"]),("article",["text","words"]),
                           ("continuation",["text","words","prior"])):
        check(set(pair[stage])=={"ru","en"},"Both languages required")
        for form in pair[stage].values():
            fields = []
            for _,key,spec,conversion in Formatter().parse(form["text"]):
                if key is not None:
                    check(not spec and not conversion,"Unsafe substitution")
                    fields.append(key)
            check(fields==required and form["system"].strip(),"Invalid fields")


def messages_for(template,stage,source,summary=None):
    form = template[source["lang"]]
    if stage=="summary":
        check(summary is None,"Unexpected material")
        body = form["text"].format(text=source["text"])
    else:
        check(stage=="article" and summary,"Only the author receives writing turns")
        if isinstance(summary,tuple):
            task,prior = summary
            check(task.strip() and prior.strip(),"Either input is empty")
            body = form["text"].format(text=task,prior=prior,words=len(source["text"].split()))
        else:
            body = form["text"].format(text=summary,words=len(source["text"].split()))
    return [dict(role="system",content=form["system"]),dict(role="user",content=body)]


def payload_for(request,config,pair,stage,source,row):
    if stage=="summary":
        return request(config,pair["summary"],"summary",source)
    if stage=="opening":
        return request(config,pair["article"],"article",source,row["summary"])
    check(stage=="article","Unexpected stage")
    return request(config,pair["continuation"],"article",source,(row["summary"],row["opening"]))


def piece_outcome(name,response):
    text = response["normalized"]
    meta = response["meta"]
    check(text==" ".join(response["raw"].split()),"Piece normalization")
    if meta["finish_reason"]=="length":
        return name+"_length_limit_"+("partial" if text else "no_text")
    if meta["finish_reason"]!="stop" or meta["status"]!="complete":
        return name+"_not_complete"
    return None if text else name+"_empty"


def accept_piece(session,job,response):
    row = session.rows[job.sid]
    reason = piece_outcome(job.name,response)
    unit = dict(name=job.name,request=digest(job.payload),response=digest(response),
                meta=response["meta"],chars=len(response["normalized"]))
    if job.name=="opening":
        row["opening"] = response["normalized"]
        row["opening_record"] = unit
        if reason is None:
            session.stage(job.sid,"article")
            return
        parts = [unit]
    else:
        check(job.name=="article" and bool(row["opening"]),"Lost opening")
        parts = [row["opening_record"],unit]
    body = "" if reason else row["opening"]+" "+response["normalized"]
    row["article"] = body
    # The envelope describes the complete delivery. No provider metadata is fabricated.
    # Both original requests and all raw (including incomplete) responses stay in the journal.
    row["article_meta"] = dict(assembly="two-turn-v1",parts=parts,
                               status="excluded" if reason else "complete",
                               finish_reason=response["meta"]["finish_reason"],
                               boundary=None if reason else len(row["opening"]),
                               sha256=None if reason else hexdigest(body.encode()))
    row.update(status="excluded" if reason else "ok",reason=reason)
    session.done += 1


def verify_delivery(parent,article):
    """Check both complete pieces in the archive when selecting a document for segmentation."""
    sid = article["source_id"]
    stem = "generation/documents/"+hexdigest(sid.encode())+"/"
    envelope = article["article_meta"]
    check(envelope["assembly"]=="two-turn-v1","Wrong envelope")
    parts = []
    for name,evidence in zip(("opening","article"),envelope["parts"],strict=True):
        prefix = stem+name+"/"
        trials = sorted(f for f in parent.files if f.startswith(prefix+"attempt-") and f.endswith(".json"))
        check(bool(trials),"Missing attempts")
        def get(f):
            v = parent.json(f)
            check(digest(v["record"])==v["sha256"],"Evidence checksum")
            return v["record"]
        req,last = get(prefix+"request.json"),get(trials[-1])
        reply = last["response"]
        check(req["source_id"]==sid and req["stage"]==evidence["name"]==name and
              req["stage_sha256"]==last["stage_sha256"] and last["state"]=="succeeded" and
              evidence["request"]==digest(req["payload"]) and evidence["response"]==digest(reply) and
              reply["meta"]==evidence["meta"] and evidence["chars"]==len(reply["normalized"]) and
              piece_outcome(name,reply) is None,"Unverified turn")
        parts.append(reply["normalized"])
    body = " ".join(parts).encode()
    check(len(parts[0])==envelope["boundary"] and
          hexdigest(body)==article["article_sha256"]==envelope["sha256"] and
          parent.bytes(article["article_path"])==body,"Composite changed")
