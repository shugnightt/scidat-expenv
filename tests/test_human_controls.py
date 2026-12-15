import unittest

import numpy as np

from research_protocol.human_controls import split_weights, scheme, score, FRESH
from research_protocol.joint_support import check_point


class Calibration(unittest.TestCase):
    def test_strata(self):
        rows = [dict(quintile=q) for q in range(5)]*9
        for fixed in (0,10):
            w = split_weights(rows,np.random.default_rng(42),75,2,fixed)
            a,b = np.hsplit(w,2)
            self.assertTrue((a.sum(axis=1)==10).all() and (b.sum(axis=1)==10).all())
            self.assertTrue((a*b==0).all())
            if fixed:
                self.assertTrue((a[:,:fixed]==1).all())

    def test_orientation(self):
        def row(i,g):
            return dict(lang="ru",source_id=str(i),tokens=100+i,origin="generated" if g else "human",quintile=i%5+1,
                        shuffle=.01*(1+(i+g*3)%7),tts=.071*(i*2-g),perturbation=.0007*(i+3*g+1))
        sides = [[row(i,g) for i in range(13)] for g in (0,1)]
        rows,w = scheme({FRESH:{"ru":sides}},"ru","swap",FRESH,9)
        scores = score(rows,w)
        for i,mask in enumerate(w):
            selected = [r for r,z in zip(rows,mask,strict=True) if z]
            self.assertEqual(len({(r["source_id"],r["origin"]) for r in selected}),26)
            expected = check_point(selected)
            for key,arr in scores.items():
                self.assertAlmostEqual(arr[i],expected[key],places=11)

    def test_disjoint_literal(self):
        people = [dict(lang="en",source_id=str(i),tokens=100+i,origin="human",quintile=i%5+1,
                       shuffle=.003*(1+i%7),tts=.073*i,perturbation=.0036*(i+5)) for i in range(35)]
        rows = people+[dict(r,origin="generated") for r in people]
        weights = split_weights(people,np.random.default_rng(41),7,3)
        scores = score(rows,weights)
        for i,mask in enumerate(weights):
            selected = [r for r,z in zip(rows,mask,strict=True) if z]
            self.assertEqual(len({r["source_id"] for r in selected}),30)
            for key,value in check_point(selected).items():
                self.assertAlmostEqual(scores[key][i],value,places=11)
