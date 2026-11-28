"""Exact disk-backed interval aggregates for long sessions; SQLite files are disposable."""
from collections import defaultdict
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

class Durations:
    def __init__(self, db, columns):
        self.db = db
        self.columns = columns

    def __contains__(self, sid):
        return self.db.execute('select 1 from spans where id=?',(sid,)).fetchone() is not None

    def key(self, row):
        return json.dumps([row['name'], *(row['labels'].get(k,'') for k in self.columns[1:])],separators=(',',':'))

    def __setitem__(self, sid, row):
        self.db.execute('insert into spans values(?,?,?,?,?,?,?,?)',(sid,row['parent_id'],row['thread_id'],self.key(row),row['start_ns'],row['end_ns'],row['duration_ns'],int(row['status']=='error')))

def ordered_union(intervals):
    last=total=0
    for start,end in intervals:
        total+=max(0,end-max(last,start))
        last=max(last,end)
    return total

def session_summary(path, journal, columns):
    rows=[]
    with TemporaryDirectory(prefix='scidat-prof-') as scratch, closing(sqlite3.connect(str(Path(scratch)/'spans.sqlite'))) as db:
        db.executescript('PRAGMA temp_store=FILE; PRAGMA cache_size=-8192; PRAGMA synchronous=OFF; CREATE TABLE spans(id INTEGER PRIMARY KEY,pid INTEGER,tid INTEGER,g TEXT,a INTEGER,b INTEGER,dt INTEGER,err INTEGER);')
        store=Durations(db,columns)
        info,_,pending=journal(path,store)
        unfinished=defaultdict(int)
        for r in pending.values(): unfinished[store.key(r)]+=1
        db.executescript('CREATE INDEX wall ON spans(g,a,b); CREATE INDEX duration ON spans(g,dt); CREATE INDEX children ON spans(pid,tid,a,b);')
        counts={g:(n,inclusive,err) for g,n,inclusive,err in db.execute('select g,count(*),sum(dt),sum(err) from spans group by g')}
        for g in sorted(set(counts)|set(unfinished), key=lambda s:str(tuple(json.loads(s)))):
            n,inc,errors=counts.get(g,(0,0,0)); ranks={}
            if n:
                for name,rank in [('p50_ns',(n-1)//2),('p95_ns',(95*n+99)//100-1),('max_ns',n-1)]:
                    ranks[name]=db.execute('select dt from spans where g=? order by dt limit 1 offset ?',(g,rank)).fetchone()[0]
            wall=ordered_union(db.execute('select a,b from spans where g=? order by a,b',(g,)))
            sub=db.execute('select p.id,max(p.a,c.a),min(p.b,c.b) from spans p join spans c on c.pid=p.id and c.tid=p.tid where p.g=? and c.a<p.b and c.b>p.a order by p.id,c.a,c.b',(g,))
            child=sum(ordered_union((a,b) for _,a,b in grp) for _,grp in groupby(sub,key=lambda r:r[0]))
            rows.append(dict(session_id=info['session_id'],attempt=(info['start'] or {}).get('attempt'),**dict(zip(columns,json.loads(g))),completed=n,errors=errors,unfinished=unfinished[g],inclusive_ns=inc,active_wall_ns=wall,same_thread_self_ns=inc-child,p50_ns=ranks.get('p50_ns'),p95_ns=ranks.get('p95_ns'),max_ns=ranks.get('max_ns')))
    return info,rows
