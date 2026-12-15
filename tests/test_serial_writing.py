import unittest
from types import SimpleNamespace

from generation.records import digest
from research_protocol.serial import proposal
from research_protocol.serial_audit import reconstruct,second
from research_protocol.serial_render import accept_piece,messages_for,validate_pair,verify_delivery
from research_protocol.writer_trial import expected_form


def packet(raw,stop="stop"):
    return dict(raw=raw,normalized=" ".join(raw.split()),
                meta=dict(status={"stop":"complete","length":"incomplete"}[stop],
                          finish_reason=stop,max_completion_tokens=65536))


class SerialWriting(unittest.TestCase):
    def test_strict_supplement(self):
        from research_protocol.serial_release import check_files
        old = {"article": 1}
        extra = {"opening": 2}
        check_files(old, {**old, **extra}, extra)
        for invalid in [old, extra, {"article": 3, **extra}, {**old, **extra, "new": 4}]:
            with self.assertRaises(ValueError):
                check_files(old, invalid, extra)
        with self.assertRaises(ValueError):
            check_files(old, old, old)

    def setUp(self):
        self.pair = proposal()
        self.src = dict(text="A confidential source that must never appear.",lang="en")
        self.cfg = dict(model="fixture")
        self.task = "Task {words}."
        self.a = packet("Opening.\n\nIt contains {text}.")
        self.b = packet("  End. ")
        self.req = expected_form(self.cfg,self.pair["article"],self.src,self.task)
        self.last = second(self.cfg,self.pair,self.src,self.task,self.a["normalized"])
        self.calls = []
        self.session = SimpleNamespace(rows={"i":{}},done=0,stage=lambda sid,k:self.calls.append((sid,k)))

    def feed(self,name,payload,response):
        accept_piece(self.session,SimpleNamespace(sid="i",name=name,payload=payload),response)
        return self.session.rows["i"]

    def test_sender(self):
        validate_pair(self.pair)
        for lang in ("en","ru"):
            src = dict(self.src,lang=lang)
            for name,material,expected in [
                ("article",self.task,expected_form(self.cfg,self.pair["article"],src,self.task)),
                ("continuation",(self.task,"text"),second(self.cfg,self.pair,src,self.task,"text"))]:
                msg = messages_for(self.pair[name],"article",src,material)
                self.assertEqual(msg,expected["messages"])
                self.assertNotIn(src["text"],msg[1]["content"])

    def test_replay_and_strict_boundary(self):
        self.feed("opening",self.req,self.a)
        self.assertEqual((self.session.done,self.calls),(0,[("i","article")]))
        row = self.feed("article",self.last,self.b)
        why,body,meta = reconstruct(self.cfg,self.pair,self.src,self.task,[(self.req,self.a),(self.last,self.b)])
        self.assertIsNone(why)
        self.assertEqual(row["article_meta"],meta)
        self.assertEqual((body,row["article"],self.session.done),("Opening. It contains {text}. End.",body,1))
        self.assertEqual(body[:meta["boundary"]],self.a["normalized"])
        self.assertEqual(body[meta["boundary"]+1:],self.b["normalized"])
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            reconstruct(self.cfg,self.pair,self.src,self.task,[(self.req,self.a),(self.req,self.b)])

    def test_empty_opening(self):
        row = self.feed("opening",self.req,packet("  "))
        self.assertEqual((row["article"],self.session.done,self.calls,row["reason"]),("",1,[],"opening_empty"))

    def test_cut_continuation(self):
        self.feed("opening",self.req,self.a)
        reply = packet("broken","length")
        row = self.feed("article",self.last,reply)
        why,body,meta = reconstruct(self.cfg,self.pair,self.src,self.task,[(self.req,self.a),(self.last,reply)])
        self.assertEqual((row["article"],body,row["reason"],meta),("","",why,row["article_meta"]))
        self.assertEqual(why,"article_length_limit_partial")

    def test_verified_archive(self):
        self.feed("opening",self.req,self.a)
        row = self.feed("article",self.last,self.b)
        meta = row["article_meta"]
        files = {}
        def put(k,x):
            files[k] = dict(record=x,sha256=digest(x))
        from pipeline.io import hexdigest
        for key,payload,reply in (("opening",self.req,self.a),("article",self.last,self.b)):
            stem = "generation/documents/"+hexdigest(b"i")+"/"+key+"/"
            put(stem+"request.json",dict(source_id="i",stage=key,payload=payload,stage_sha256="hash"))
            put(stem+"attempt-000001.json",dict(state="succeeded",stage_sha256="hash",response=reply))
        item = dict(source_id="i",article_path="corpus/i.txt",article_sha256=meta["sha256"],article_meta=meta)
        archive = SimpleNamespace(files=files,json=files.__getitem__,bytes=lambda k:row["article"].encode())
        verify_delivery(archive,item)
        meta["boundary"]+=1
        with self.assertRaises(ValueError):
            verify_delivery(archive,item)
