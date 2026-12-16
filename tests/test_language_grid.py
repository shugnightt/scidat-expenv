import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from research_protocol import language_grid as lg
from research_protocol import language_coverage as lc
from research_protocol import language_pairs as lp


class LanguageGrid(unittest.TestCase):
    def setUp(self):
        self.parents = []
        self.rows = {k: [] for k in ('a','b','c')}
        for l, lang in enumerate(('ru','en')):
            for i in range(10):
                sid = f"{lang}-{i}"
                parent = dict(lang=lang,source_id=sid,quintile=i%5+1,sha256=sid,
                              rank_sha256=sid,duplicate_group=sid,status="ok")
                self.parents.append(parent)
                for k, arm in enumerate(self.rows):
                    for o in lg.ORIGINS:
                        a = 0 if o=='human' else k+1
                        self.rows[arm].append(dict(parent,pair_id=sid,origin=o,ordinal=0,
                            tts=7.1 + (l*20 + i*i + a*i + .15*a)/24,
                            shuffle=.01*(1+(i+2*l+a)**2/5),
                            perturbation=(.01+l*.05)*(1+(a-i)/20),
                            text_sha256=sid+str(a),measurement_signature='sig',
                            mle=1,phd=2,tokens=50+i))

    def test_grid(self):
        spec=dict(names=list(self.rows),parents=self.parents,base='a',signature='sig')
        def fake(path):
            return self.rows[path.parent.name], {}
        with tempfile.TemporaryDirectory() as name, patch.object(lg,'REPEATS',18), patch.object(lg,'load',fake):
            result=lg.evaluate(Path(name),Path(name),'test',spec,spec)
            self.assertEqual(len(result['cells']),9)
            audit=lc.audit(Path(name),dict(blocks=dict(test=result),repeats=18))
            self.assertEqual(len(audit['test']),9)
            with np.load(Path(name)/"test.npz") as snapshot:
                draws=dict(snapshot)
            roster=lg.read(Path(name)/"test-roster.json")["parents"]
            for k,cell in enumerate(result['cells']):
                for ix in [0,5,11]:
                    sample=[]
                    for t,p in enumerate(roster):
                        arm=cell[p["lang"]]
                        for r in self.rows[arm]:
                            if r["source_id"]==p["source_id"]:
                                sample.extend(dict(r,occurrence=i) for i in range(draws["weights"][ix,t]))
                    np.testing.assert_allclose(lg.native(sample)[1:],draws["values"][k,ix,[4,1,2]],atol=1.e-12)

    def test_two_release_support(self):
        names = ('a', 'b')
        info = dict(signature='sig', arms={k:dict(observations=k) for k in names})
        with tempfile.TemporaryDirectory() as name, patch.object(lg, 'REPEATS', 18), \
                patch.object(lg, 'load', lambda path: (self.rows[path.parent.name], {})), \
                patch.object(lg, 'members', return_value=(self.parents, info)):
            args = Path(name), Path(name), 'pair', names, {k:k for k in names}
            result = lp.evaluate(*args)
            self.assertEqual(lp.evaluate(*args), result)
            self.assertEqual(len(result['cells']), 4)
            for i in (1, 2):
                c = result['cells'][i]
                self.assertGreater(c['shares']['between'], 0)
                self.assertEqual(len(c['own']['bounds'][0]), 3)
                self.assertEqual(c['fixed']['strict'], c['audit']['both_point'])

    def test_dominance_with_ties(self):
        x=np.array([[[0,1,1]],[[0,1,1]],[[0,2,1]],[[2,0,1]]])
        self.assertEqual(lg.frontier(x).ravel().tolist(),[True,True,False,True])

    def test_balance(self):
        self.assertEqual(len(lg.restrict(self.parents[3:],self.parents)),14)
        duplicate=[dict(p,duplicate_group='dup') for p in self.parents]
        with self.assertRaises(ValueError):
            lg.restrict(duplicate,duplicate)

    def test_release_diagonal(self):
        data={k:{(r['source_id'],r['origin']):r for r in v} for k,v in self.rows.items()}
        meta={'releases':{k:dict(RU=[10],EN=[10],ALL=lg.native(v)) for k,v in self.rows.items()}}
        result,roster=lc.row('b',data,dict.fromkeys(data,self.parents),meta)
        self.assertEqual(len(roster['b']),20)
        self.assertEqual(len(result),3)

    def test_ownership(self):
        spec=dict(names=list(self.rows),parents=self.parents,base='a',signature='sig')
        self.rows['c'][0]['shuffle']=1.1
        with patch.object(lg,'load',lambda p:(self.rows[p.parent.name], {})):
            with self.assertRaisesRegex(ValueError,'Human texts'):
                lg.read_block(Path('.'),spec,self.parents,'ru')
