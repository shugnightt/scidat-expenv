import unittest

import numpy as np

from measurement.statistics import tts_histogram
from research_protocol.paired_grid import grouped_bins
from research_protocol.stage_effects import ORDER, compare, directed_draws


def cell(kl,shift,shuffle,w1,rev):
    return [kl,abs(shift),shuffle,w1,shift,rev+kl,rev]


class Stages(unittest.TestCase):
    def test_strict_joint_not_two_separate_counts(self):
        p = np.array([cell(3,-1,2,2,3),cell(1,-3,1,1,1),
                      cell(.5,-.5,.5,.5,.5),cell(1,1,1,1,1)])
        a,b = p.copy(),p.copy()
        a[2] = cell(2,-.5,.5,.5,.5)
        b[2] = cell(.5,-2,.5,.5,.5)
        item = compare(p,np.array([a,b,p]))
        v = item["alternatives"][ORDER[2]]
        self.assertTrue(v["dominates"])
        self.assertEqual(v["joint"],1)
        self.assertEqual(v["vs_plain"]["joint"],2)
        self.assertEqual(v["vs_old"]["joint"],2)
        self.assertEqual(v["marginal"],[2,2,3])
        self.assertEqual(item["alternatives"][ORDER[3]]["joint"],0)
        self.assertFalse(item["alternatives"][ORDER[3]]["dominates"])

    def test_simple_effects_and_interaction(self):
        p = np.array([cell(6,-1,1,8,2),cell(1,-6,2,2,1),
                      cell(3,-3,2,3,1),cell(5,-2,2,4,2)])
        x = compare(p,np.stack([p,p]))
        for key in ("notes_proximity","task_shift","plain_shift"):
            self.assertEqual(x[key],dict(joint=2,point=True))
        self.assertEqual(x["effects"]["interaction"]["point"][0],1)
        self.assertEqual(x["effects"]["notes_mean"]["point"][0],3.5)
        self.assertEqual(x["effects"]["detailed_mean"]["point"][0],1.5)
        p[0,6] = 4
        with self.assertRaises(ValueError):
            compare(p,np.stack([p,p]))

    def test_directed_repeated_parents_unequal_segment_counts(self):
        groups = []
        edges = np.linspace(0,12,13)
        for turn in (0,1):
            rows = [dict(tts=x,pair_id=i,origin=side) for i,base in enumerate((0,3,9))
                    for side,values in (("human",[base,base+1]),("generated",[base+2+turn]))
                    for x in values]
            groups.append(grouped_bins(rows,{j:j for j in range(3)},edges))
        weights = np.array([[1,1,1],[0,2,1],[2,1,0],[0,3,0]])
        for adaptive in (False,True):
            result = directed_draws(groups,weights,adaptive)
            for i,w in enumerate(weights):
                expanded = [[np.repeat(x,w[j]) for x,j,_ in group] for group in groups]
                all_x = np.concatenate([a for group in expanded for a in group])
                cuts = np.linspace(all_x.min(),all_x.max(),13) if adaptive else edges
                for j,pair in enumerate(expanded):
                    ref = tts_histogram(*pair,edges=cuts)["profiles"][0]
                    np.testing.assert_allclose(result[j][i],[ref["forward"],ref["reverse"]],rtol=0,atol=2e-14)
